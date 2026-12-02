import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from training.audit import audit_directory, audit_rows, check_physics, validate_record
from training.data import dump_json, generate, render
from training.train import DEFAULT_CONFIG, check_lengths, preflight


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.rows = generate()
        self.train = [r for r in self.rows if r["split"] == "train"]
        self.validation = [r for r in self.rows if r["split"] == "validation"]

    def test_deterministic_balanced_template_holdout(self):
        self.assertEqual(self.rows, generate())
        self.assertNotEqual(self.rows, generate(43))
        report = audit_rows(self.train, self.validation)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(report["counts"], {"train": 160, "validation": 40})
        self.assertEqual(set(report["topics"].values()), {50})
        self.assertFalse(report["family_overlap"])

    def test_known_physical_cases_and_unit_conversion(self):
        cases = [
            ("bragg_spacing", {"wavelength": 0.154, "theta": 30}, 0.154),
            ("fick_flux", {"D": 1e-10, "c_left": 20, "c_right": 10, "thickness": 1}, 1e-6),
            ("rms_displacement", {"D": 1e-12, "time": 50}, 10),
            ("axial_extension", {"stress": 100, "E": 200, "length": 100}, 0.05),
            ("shear_strain", {"tau": 50, "G": 50}, 0.001),
            ("elastic_energy", {"stress": 100, "E": 200}, 25000),
            ("diffusivity_conversion", {"value": 0.1, "reverse": False}, 1e-5),
            ("length_conversion", {"value": 0.1, "reverse": True}, 1e8),
        ]
        for family, p, expected in cases:
            with self.subTest(family=family):
                self.assertTrue(math.isclose(render(family, p)[2], expected, rel_tol=1e-12))
                check_physics(family, p, expected)
                with self.assertRaises(ValueError):
                    check_physics(family, p, expected * 1000)

    def test_tampered_question_answer_unit_and_solution_rejected(self):
        for key, value in (("answer", 999), ("answer_unit", "kg/m^3"),
                           ("prompt", [{"role": "user", "content": "different problem"}]),
                           ("completion", [{"role": "assistant", "content": "\\boxed{999}"}])):
            row = copy.deepcopy(self.rows[0])
            row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_record(row)

    def test_duplicate_ids_and_family_leakage_rejected(self):
        report = audit_rows(self.train, self.validation + [self.train[0]])
        self.assertFalse(report["passed"])
        self.assertTrue(any("Families cross splits" in error for error in report["errors"]))
        self.assertTrue(any("duplicate qid" in error for error in report["errors"]))

    def test_benchmark_exact_and_number_changed_overlap_detected(self):
        question = self.train[0]["prompt"][-1]["content"]
        benchmark = [("exact", question), ("numbers", question.replace("mol", "mole", 1))]
        report = audit_rows(self.train, self.validation, benchmark)
        self.assertFalse(report["passed"])
        self.assertTrue(any(m["exact"] for m in report["benchmark_candidates"]))
        self.assertTrue(any(m["benchmark_qid"] == "numbers" for m in report["benchmark_candidates"]))

    def test_preflight_rejects_missing_screen_and_stale_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in (("train", self.train), ("validation", self.validation)):
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            report = audit_directory(root)
            dump_json(root / "audit.json", report)
            config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "benchmark-parquet"):
                preflight(root, config)
            # A controlled report fixture tests file-integrity validation without pandas.
            report["benchmark_screening"] = "completed"
            report["benchmark_sha256"] = "fixture"
            dump_json(root / "audit.json", report)
            self.assertEqual(len(preflight(root, config)[0]), 160)
            with (root / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "changed after audit"):
                preflight(root, config)

    def test_length_limit_refuses_silent_truncation(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return list(range(101))
        with self.assertRaisesRegex(ValueError, "refusing truncation"):
            check_lengths(self.rows[:1], Tokenizer(), 100)
        self.assertEqual(check_lengths(self.rows[:1], Tokenizer(), 101)["max"], 101)


if __name__ == "__main__":
    unittest.main()
