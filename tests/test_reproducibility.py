import unittest

from evaluation.compare_runs import compare
from evaluation.run_artifacts import normalize_response, select_samples, selected_records_sha256, summarize


def entry(qid, answer="1"):
    return {
        "qid": qid,
        "type": "NUM",
        "question": f"Question {qid}",
        "answer": answer,
        "image": [],
        "difficulty_level": "easy",
        "primary_category": "Materials: Metals",
    }


class ReproducibilityTests(unittest.TestCase):
    def test_seeded_sample_is_independent_of_source_order(self):
        rows = [entry(str(i)) for i in range(30)]
        first = select_samples(rows, 8, seed=7)
        second = select_samples(list(reversed(rows)), 8, seed=7)
        self.assertEqual([row["qid"] for row in first], [row["qid"] for row in second])
        self.assertEqual(selected_records_sha256(first), selected_records_sha256(second))
        self.assertNotEqual(
            [row["qid"] for row in first],
            [row["qid"] for row in select_samples(rows, 8, seed=8)],
        )

    def test_failed_generation_keeps_reference_and_denominator(self):
        good = normalize_response(entry("a"), {"full_output": "\\boxed{1}", "final_answer": "1"})
        good["is_correct"] = True
        failed = normalize_response(entry("b", "2"), {"correct_answer": "", "error": "API timeout"})
        failed["is_correct"] = False
        self.assertEqual(failed["correct_answer"], "2")
        self.assertEqual(failed["status"], "generation_error")
        stats = summarize([good, failed])["overall"]
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertEqual(stats["generation_failures"], 1)

    def test_missing_reference_is_reported_separately(self):
        valid_zero = normalize_response(entry("zero", 0), {"full_output": r"\boxed{0}", "final_answer": "0"})
        valid_zero["is_correct"] = True
        missing = normalize_response(entry("missing", ""), {"full_output": r"\boxed{1}", "final_answer": "1"})
        missing["is_correct"] = False
        stats = summarize([valid_zero, missing])["overall"]
        self.assertTrue(valid_zero["reference_present"])
        self.assertEqual(valid_zero["correct_answer"], "0")
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertEqual(stats["gradable_accuracy"], 1.0)
        self.assertEqual(stats["missing_reference"], 1)

    def test_paired_comparison_requires_same_dataset_and_reports_delta(self):
        manifest = {"dataset": "example", "split": "test", "dataset_revision": "sha", "selected_records_sha256": "hash"}
        baseline = {"a": {"qid": "a", "correct_answer": "1", "is_correct": "False"},
                    "b": {"qid": "b", "correct_answer": "2", "is_correct": "True"}}
        candidate = {"a": {"qid": "a", "correct_answer": "1", "is_correct": "True"},
                     "b": {"qid": "b", "correct_answer": "2", "is_correct": "True"}}
        result = compare((manifest, baseline), (manifest, candidate), bootstrap_samples=100, seed=5)
        self.assertEqual(result["accuracy_delta"], 0.5)
        self.assertEqual(result["candidate_only_correct"], 1)
        self.assertEqual(result["baseline_only_correct"], 0)
        self.assertEqual(result["candidate_only_correct_qids"], ["a"])
        self.assertEqual(result["by_question_type"]["unknown"]["accuracy_delta"], 0.5)
        with self.assertRaisesRegex(ValueError, "selected_records_sha256"):
            compare((manifest, baseline), ({**manifest, "selected_records_sha256": "other"}, candidate))


if __name__ == "__main__":
    unittest.main()
