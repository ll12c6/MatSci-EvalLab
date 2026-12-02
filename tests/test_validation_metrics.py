import copy
import unittest
from training.data import generate
from training.validation_metrics import grade, scalar, evaluate_pairs, build_report


class ValidationMetricsTests(unittest.TestCase):
    def test_scalar_supported_notation_and_invalid_input(self):
        for text, expected in [(r"2\times10^{6}", 2e6), ("2,000,000", 2e6),
                               (r"\frac{1}{4}", .25), ("1.2e-8", 1.2e-8)]:
            self.assertEqual(scalar(text), expected)
        for text in ("2,3", "2000000 Pa", "nan", "inf", "1e999", "__import__('os')", "1+2"):
            self.assertIsNone(scalar(text))

    def test_last_box_only_and_no_mining_reasoning(self):
        self.assertFalse(grade(r"Reference-looking calculation: 2. \boxed{3}", 2)["is_correct"])
        self.assertFalse(grade(r"\boxed{2} then \boxed{3}", 2)["is_correct"])
        self.assertFalse(grade(r"\boxed{2} then \boxed{", 2)["is_correct"])
        self.assertFalse(grade("The answer is 2.", 2)["answer_extracted"])
        result = grade(r"\boxed{1} correction: \boxed{2}", 2)
        self.assertTrue(result["is_correct"])
        self.assertFalse(result["format_valid"])

    def test_tiny_values_do_not_use_large_absolute_tolerance(self):
        self.assertFalse(grade(r"\boxed{0}", 1e-12)["is_correct"])
        self.assertFalse(grade(r"\boxed{1e-10}", 0)["is_correct"])
        self.assertTrue(grade(r"\boxed{0}", 0)["is_correct"])
        self.assertTrue(grade(r"\boxed{1.005e-12}", 1e-12)["is_correct"])
        self.assertFalse(grade(r"\boxed{1.02e-12}", 1e-12)["is_correct"])

    def fixture(self):
        rows = [r for r in generate() if r["split"] == "validation"][:2]
        lookup = {r["prompt"][-1]["content"]: r["answer"] for r in rows}
        calls = []
        def fake(messages, mode):
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            calls.append(mode)
            if mode == "base" and len(calls) == 1:
                raise RuntimeError("injected generation failure")
            value = lookup[messages[-1]["content"]] if mode == "adapter" else 999
            return {"output": f"\\boxed{{{value}}}", "generated_tokens": 12, "seconds": .1,
                    "finish_reason": "stop", "error": None}
        return rows, list(evaluate_pairs(rows, fake)), calls

    def test_generation_failure_keeps_denominator_and_pairing(self):
        rows, results, calls = self.fixture()
        self.assertEqual(calls, ["base", "adapter", "adapter", "base"])
        report = build_report(results, [r["qid"] for r in rows], {"dataset": "fixture"})
        self.assertEqual(report["overall"]["base"]["questions"], 2)
        self.assertEqual(report["overall"]["base"]["generation_failures"], 1)
        self.assertEqual(report["overall"]["adapter"]["accuracy"], 1)
        self.assertEqual(report["paired_comparison"]["accuracy_delta"], 1)

    def test_partial_pairs_duplicates_and_reference_drift_rejected(self):
        rows, results, _ = self.fixture()
        qids = [r["qid"] for r in rows]
        for bad in (results[:-1], results + [results[0]]):
            with self.assertRaises(ValueError):
                build_report(bad, qids, {})
        changed = copy.deepcopy(results)
        changed[0]["correct_answer"] = "different"
        with self.assertRaisesRegex(ValueError, "Reference"):
            build_report(changed, qids, {})


if __name__ == "__main__":
    unittest.main()
