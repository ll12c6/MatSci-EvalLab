import copy
import unittest
from training.data import generate
from training.budget_diagnostic import select_rows, cohort_hash, budget_report
from training.validation_metrics import evaluate_pairs


class BudgetDiagnosticTests(unittest.TestCase):
    def test_balanced_subset_is_stable_and_answer_independent(self):
        rows = [r for r in generate() if r["split"] == "validation"]
        subset = select_rows(rows, 3)
        self.assertEqual(len(subset), 12)
        self.assertEqual(subset, select_rows(rows[::-1], 3))
        self.assertEqual(cohort_hash(subset), cohort_hash(subset[::-1]))
        changed = copy.deepcopy(rows)
        for row in changed:
            row["answer"] = 999
        self.assertEqual([r["qid"] for r in subset], [r["qid"] for r in select_rows(changed, 3)])
        with self.assertRaises(ValueError):
            select_rows(rows, 11)

    def test_budget_report_compares_only_same_questions(self):
        rows = [r for r in generate() if r["split"] == "validation"][:2]
        def fake(messages, mode):
            return {"output": r"\boxed{0}", "generated_tokens": 2, "seconds": .1,
                    "finish_reason": "stop", "error": None}
        results = list(evaluate_pairs(rows, fake))
        report = budget_report(results, results, {}, 512, 1024)
        self.assertEqual(report["questions"], 2)
        self.assertEqual(report["by_mode"]["base"]["paired_comparison"]["accuracy_delta"], 0)
        with self.assertRaises(ValueError):
            budget_report(results[:-1], results, {}, 512, 1024)


if __name__ == "__main__":
    unittest.main()
