import copy
import json
from pathlib import Path
import tempfile
import unittest

from training.budget_diagnostic import cohort_hash, load_benchmark_source, token_prefix_report
from training.data import sha256
from training.generation import PROTOCOL
from training.validation_metrics import evaluate_pairs


class TransferBudgetTests(unittest.TestCase):
    def fixture(self, root):
        rows = [{"qid": "one", "family": "metal", "topic": "metal",
                 "answer": 2.0, "prompt": [{"role": "user", "content": "Compute 1 + 1."}]}]
        def fake(messages, mode):
            return {"output": r"\boxed{2}", "generated_tokens": 3, "token_ids": [1, 2, 3],
                    "input_ids_sha256": "input", "seconds": .1, "finish_reason": "stop", "error": None}
        responses = list(evaluate_pairs(rows, fake))
        response_path = root / "responses.jsonl"
        response_path.write_text("\n".join(json.dumps(r) for r in responses), encoding="utf-8")
        protocol = {"qids": ["one"], "max_new_tokens": 512, "parquet_sha256": "data",
                    "selected_records_sha256": cohort_hash(rows), "scope": "transfer pilot",
                    "selection": "frozen before generation"}
        provenance = {"status": "completed", "max_new_tokens": 512, "model_id": "frozen-model",
                      "generation_protocol": PROTOCOL, "effective_generation_config": {
                          "do_sample": False, "num_beams": 1, "num_return_sequences": 1,
                          "max_new_tokens": 512, "use_cache": True},
                      "responses_sha256": sha256(response_path), "qids": protocol["qids"],
                      "evaluation_dataset_sha256": "data", "scope": protocol["scope"],
                      "selected_records_sha256": cohort_hash(rows), "benchmark_cohort": protocol,
                      "benchmark_cohort_sha256": "frozen-protocol",
                      "code_sha256": {name: sha256(Path("training") / name) for name in
                          ("validation_metrics.py", "generation.py", "train.py", "benchmark_cohort.py")}}
        source = root / "comparison.json"
        source.write_text(json.dumps({"provenance": provenance}), encoding="utf-8")
        target = {**protocol, "max_new_tokens": 1024, "budget_diagnostic": {
            "source_report": str(source), "source_report_sha256": sha256(source),
            "source_cohort_sha256": "frozen-protocol", "source_max_new_tokens": 512}}
        return source, rows, target

    def test_accepts_only_budget_change_and_rejects_cohort_or_pin_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, rows, target = self.fixture(Path(tmp))
            expected = {"model_id": "frozen-model"}
            _, selected = load_benchmark_source(source, expected, rows, 1024, target)
            self.assertEqual(len(selected), 2)
            for key, value in [("selection", "after seeing outcomes"), ("qids", ["another"]),
                               ("parquet_sha256", "changed"), ("max_new_tokens", 2048)]:
                changed = copy.deepcopy(target)
                changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_benchmark_source(source, expected, rows, 1024, changed)
            changed = copy.deepcopy(target)
            changed["budget_diagnostic"]["source_report_sha256"] = "tampered"
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                load_benchmark_source(source, expected, rows, 1024, changed)
            with self.assertRaisesRegex(ValueError, "model_id"):
                load_benchmark_source(source, {"model_id": "other-model"}, rows, 1024, target)

    def test_rejects_changed_responses_and_grader_even_if_report_is_repinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, rows, target = self.fixture(Path(tmp))
            response_path = source.parent / "responses.jsonl"
            original = response_path.read_bytes()
            response_path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "responses changed"):
                load_benchmark_source(source, {}, rows, 1024, target)
            response_path.write_bytes(original)
            report = json.loads(source.read_text(encoding="utf-8"))
            report["provenance"]["code_sha256"]["validation_metrics.py"] = "changed-grader"
            source.write_text(json.dumps(report), encoding="utf-8")
            target["budget_diagnostic"]["source_report_sha256"] = sha256(source)
            with self.assertRaisesRegex(ValueError, "scoring/model/prompt code changed"):
                load_benchmark_source(source, {}, rows, 1024, target)

    def test_prefix_check_distinguishes_continuations_eos_and_input_changes(self):
        old = [{"qid": "q", "mode": "base", "token_ids": [1, 2],
                "input_ids_sha256": "a", "finish_reason": "length"},
               {"qid": "q", "mode": "adapter", "token_ids": [3, 4],
                "input_ids_sha256": "a", "finish_reason": "stop"}]
        new = copy.deepcopy(old)
        new[0]["token_ids"] += [5, 6]
        self.assertTrue(token_prefix_report(old, new)["passed"])
        for index, key, value in [(0, "token_ids", [9, 2, 5]), (0, "input_ids_sha256", "changed"),
                                  (1, "token_ids", [3, 4, 5]), (1, "finish_reason", "length")]:
            changed = copy.deepcopy(new)
            changed[index][key] = value
            with self.subTest(index=index, key=key):
                result = token_prefix_report(old, changed)
                self.assertFalse(result["passed"])
                self.assertEqual(result["by_mode"][old[index]["mode"]]["mismatched_qids"], ["q"])
        new[0].pop("token_ids")
        result = token_prefix_report(old, new)
        self.assertFalse(result["passed"])
        self.assertEqual(result["by_mode"]["base"]["unavailable_qids"], ["q"])


if __name__ == "__main__":
    unittest.main()
