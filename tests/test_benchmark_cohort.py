import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import benchmark_cohort as cohort
from training.data import sha256
from training.budget_diagnostic import cohort_hash


def record(qid, answer="2.5"):
    return {"qid": qid, "type": "NUM", "number_of_answers": "single", "image": [],
            "answer": answer, "question": "Find the density.", "unit": "g/cm^3",
            "solution": "SECRET_REFERENCE_SOLUTION", "primary_category": "Properties"}


class BenchmarkCohortTests(unittest.TestCase):
    def test_filters_and_prompt_never_contains_solution_or_gold(self):
        base = record("a", "928374.123")
        row = cohort.as_evaluation_row(base)
        prompt = json.dumps(row["prompt"])
        self.assertIn("g/cm^3", prompt)
        self.assertNotIn("928374.123", prompt)
        self.assertNotIn("SECRET_REFERENCE_SOLUTION", prompt)
        for key, value in (("type", "FORMULA"), ("number_of_answers", "multiple"),
                           ("image", ["image"]), ("answer", ""), ("answer", "(1, 2)"), ("answer", "nan")):
            changed = {**base, key: value}
            self.assertIsNone(cohort.as_evaluation_row(changed), (key, value))

    def test_selection_is_stable_answer_independent_and_excludes_old_questions(self):
        rows = [record(str(i)) for i in range(12)]
        rows[0]["question"] = "Too long"
        def length(messages):
            return 2048 if "Too long" in messages[-1]["content"] else 20
        first, lengths, counts = cohort.select_cohort(rows, {"1"}, length, size=5)
        second, _, _ = cohort.select_cohort(rows[::-1], {"1"}, length, size=5)
        self.assertEqual(first, second)
        self.assertFalse({"0", "1"} & {r["qid"] for r in first})
        changed = [{**r, "answer": "987.65"} for r in rows]
        third, _, _ = cohort.select_cohort(changed, {"1"}, length, size=5)
        self.assertEqual([r["qid"] for r in first], [r["qid"] for r in third])
        self.assertEqual(counts["eligible"], 10)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cohort.select_cohort(rows + [rows[0]], set(), length, size=5)

    def test_frozen_cohort_rejects_changed_data_model_and_prior_overlap(self):
        rows = [record("a"), record("b")]
        selected = [cohort.as_evaluation_row(r) for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            (run / "run.json").write_text('{"status":"trained"}')
            parquet = root / "fixture.parquet"
            parquet.write_bytes(b"controlled fixture")
            protocol = {"format": cohort.FORMAT, "preparation_code_sha256": sha256(cohort.__file__),
                        "training_run_manifest_sha256": sha256(run / "run.json"), "parquet": str(parquet),
                        "parquet_sha256": sha256(parquet), "sample_size": 2, "qids": ["a", "b"],
                        "excluded_qids": [], "selected_records_sha256": cohort_hash(selected)}
            path = root / "cohort.json"
            path.write_text(json.dumps(protocol))
            with patch.object(cohort, "PARQUET_SHA256", sha256(parquet)), \
                    patch.object(cohort, "read_benchmark", return_value=rows):
                self.assertEqual(cohort.load_cohort(path, run)[1], selected)
                bad = copy.deepcopy(protocol)
                bad["excluded_qids"] = ["a"]
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    cohort.load_cohort(path, run)
                path.write_text(json.dumps(protocol))
                rows[0]["question"] = "Changed question"
                with self.assertRaisesRegex(ValueError, "records/prompts changed"):
                    cohort.load_cohort(path, run)
                (run / "run.json").write_text('{"status":"other"}')
                with self.assertRaisesRegex(ValueError, "frozen V2"):
                    cohort.load_cohort(path, run)


if __name__ == "__main__":
    unittest.main()
