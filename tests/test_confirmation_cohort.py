import copy
import json
from pathlib import Path
import tempfile
import unittest

from training import confirmation_cohort as confirmation
from training.benchmark_cohort import FORMAT
from training.data import sha256
from training.generation import PROTOCOL


class ConfirmationCohortTests(unittest.TestCase):
    def test_history_excludes_whole_csv_and_json_cohorts_including_partial_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "legacy.csv").write_text("qid,is_correct\nold-csv,False\n", encoding="utf-8")
            for name, payload in {
                "completed": {"status": "completed", "qids": ["old-json"],
                              "benchmark_cohort": {"format": FORMAT, "qids": ["old-json"]}},
                "partial": {"status": "failed", "qids": ["attempted"],
                            "benchmark_cohort": {"format": FORMAT, "qids": ["attempted", "not-yet-generated"]}},
                "synthetic": {"status": "completed", "qids": ["synthetic-only"]}
            }.items():
                folder = root / name
                folder.mkdir()
                (folder / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
            excluded, sources = confirmation.prior_questions(root)
            self.assertEqual(excluded, {"old-csv", "old-json", "attempted", "not-yet-generated"})
            self.assertEqual(len(sources), 3)
            (root / "legacy.csv").write_text("qid,is_correct\nold-csv,True\n", encoding="utf-8")
            self.assertEqual(confirmation.prior_questions(root)[0], excluded)
            for item in sources[1:]:
                self.assertEqual(item["sha256"], sha256(item["path"]))

    def fixture(self, root):
        responses = root / "responses.jsonl"
        responses.write_text("{}\n", encoding="utf-8")
        source = root / "comparison.json"
        provenance = {"status": "completed", "max_new_tokens": 1024, "qids": ["old"],
                      "run_manifest_sha256": "trained-manifest", "evaluation_dataset_sha256": "data",
                      "responses_sha256": sha256(responses), "generation_protocol": PROTOCOL,
                      "effective_generation_config": {"do_sample": False, "num_beams": 1,
                          "num_return_sequences": 1, "max_new_tokens": 1024, "use_cache": True},
                      "code_sha256": {name: sha256(Path("training") / name) for name in
                          ("validation_metrics.py", "generation.py", "train.py", "benchmark_cohort.py")}}
        source.write_text(json.dumps({"provenance": provenance,
                         "budget_comparison": {"token_prefix_check": {"passed": True}}}), encoding="utf-8")
        evidence = root / "old.csv"
        evidence.write_text("qid\nold\n", encoding="utf-8")
        protocol = {"sample_size": 60, "qids": [f"new-{i}" for i in range(60)], "max_new_tokens": 1024,
                    "training_run_manifest_sha256": "trained-manifest", "parquet_sha256": "data",
                    "excluded_qids": ["old"], "exclusion_sources": [
                        {"path": str(evidence), "sha256": sha256(evidence)}],
                    "confirmation": {"format": confirmation.CONFIRMATION,
                        "code_sha256": sha256(confirmation.__file__), "source_report": str(source),
                        "source_report_sha256": sha256(source)}}
        return protocol

    def test_confirmation_rejects_overlap_budget_model_and_history_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol = self.fixture(Path(tmp))
            confirmation.validate_confirmation(protocol)
            for field, value in [("excluded_qids", []), ("max_new_tokens", 2048),
                                 ("training_run_manifest_sha256", "new-adapter"),
                                 ("qids", ["old"] + protocol["qids"][1:]),
                                 ("sample_size", 20)]:
                changed = copy.deepcopy(protocol)
                changed[field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    confirmation.validate_confirmation(changed)
            Path(protocol["exclusion_sources"][0]["path"]).write_text("qid\nchanged\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exclusion evidence"):
                confirmation.validate_confirmation(protocol)

    def test_source_requires_completed_verified_pilot_and_unchanged_grader(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol = self.fixture(Path(tmp))
            path = Path(protocol["confirmation"]["source_report"])
            original = json.loads(path.read_text(encoding="utf-8"))
            for field in ["status", "prefix", "grader"]:
                changed = copy.deepcopy(original)
                if field == "status":
                    changed["provenance"]["status"] = "failed"
                elif field == "prefix":
                    changed["budget_comparison"]["token_prefix_check"]["passed"] = False
                else:
                    changed["provenance"]["code_sha256"]["validation_metrics.py"] = "changed"
                path.write_text(json.dumps(changed), encoding="utf-8")
                protocol["confirmation"]["source_report_sha256"] = sha256(path)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    confirmation.validate_confirmation(protocol)

    def test_existing_frozen_cohort_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "frozen.json"
            output.write_text("already frozen", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already frozen"):
                confirmation.freeze(Path(tmp) / "missing-source.json", output)
            self.assertEqual(output.read_text(encoding="utf-8"), "already frozen")


if __name__ == "__main__":
    unittest.main()
