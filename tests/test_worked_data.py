import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from training.data import generate, make_record, dump_json, sha256
from training.worked_data import PROFILE, rewrite, worked_completion, audit_worked
from training.train import preflight, DEFAULT_CONFIG
from training.compare_adapters import compare_reports
from training.validation_metrics import evaluate_pairs, build_report


class WorkedDataTests(unittest.TestCase):
    def test_known_intermediate_calculations(self):
        cases = [
            ("cell_density", {"n": 1, "M": 60, "a": 500}, {"Cell edge": 5e-8, "Cell volume": 1.25e-22}),
            ("bragg_spacing", {"wavelength": .154, "theta": 30}, {"Sine of the Bragg angle": .5, "Interplanar spacing": .154}),
            ("arrhenius_diffusivity", {"D0": 1e-5, "Q": 8.31446261815324, "T": 1000},
             {"Dimensionless exponent": -1, "Exponential factor": .3678794411714423}),
            ("fick_flux", {"D": 1e-10, "c_left": 20, "c_right": 10, "thickness": 1},
             {"Slab thickness": .001, "Concentration gradient": -10000, "Flux in positive x": 1e-6}),
            ("axial_extension", {"stress": 100, "E": 200, "length": 100}, {"Axial strain": .0005, "Extension": .05}),
            ("shear_strain", {"tau": 50, "G": 50}, {"Shear modulus": 50000, "Engineering shear strain": .001}),
            ("pressure_conversion", {"value": 10, "reverse": False}, {"Converted value": 1e7}),
            ("length_conversion", {"value": 5e-9, "reverse": True}, {"Converted value": 5}),
        ]
        for family, parameters, expected in cases:
            with self.subTest(family=family):
                row = make_record(family, parameters, 42, 1)
                completion, steps = worked_completion(row)
                actual = {s["name"]: s["value"] for s in steps}
                for name, value in expected.items():
                    self.assertTrue(math.isclose(actual[name], value, rel_tol=1e-12), name)
                self.assertEqual(completion.count(r"\boxed{"), 1)
                self.assertIn("\n", completion)

    def test_all_480_displayed_arithmetic_steps_recompute(self):
        import ast
        import operator
        binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv, ast.Pow: operator.pow}
        def calculate(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return node.value
            if isinstance(node, ast.Name) and node.id == "pi":
                return math.pi
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                return (-1 if isinstance(node.op, ast.USub) else 1) * calculate(node.operand)
            if isinstance(node, ast.BinOp) and type(node.op) in binary:
                return binary[type(node.op)](calculate(node.left), calculate(node.right))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
                return {"sin": math.sin, "exp": math.exp}[node.func.id](calculate(node.args[0]))
            raise ValueError("Unsupported arithmetic in worked example")
        count = 0
        for row in generate():
            if row["split"] != "train":
                continue
            _, steps = worked_completion(row)
            for step in steps:
                if step["name"] == "Unit scale":
                    one, src, label, dst = step["expression"].split()
                    self.assertEqual((one, label), ("1", "in"))
                    scale = {"Pa": 1., "MPa": 1e6, "m": 1., "nm": 1e-9}
                    value = scale[src] / scale[dst]
                else:
                    value = calculate(ast.parse(step["expression"].replace("^", "**"), mode="eval").body)
                self.assertTrue(math.isclose(value, step["value"], rel_tol=1e-7, abs_tol=0),
                                (row["qid"], step, value))
                count += 1
        self.assertEqual(count, 480)

    def test_only_completions_change_and_validation_is_rejected_for_rewriting(self):
        rows = generate()
        train = [r for r in rows if r["split"] == "train"]
        validation = [r for r in rows if r["split"] == "validation"]
        new = [rewrite(r) for r in train]
        self.assertTrue(audit_worked(new, validation)["passed"])
        for before, after in zip(train, new):
            for key in before.keys() - {"completion"}:
                self.assertEqual(before[key], after[key])
            self.assertNotEqual(before["completion"], after["completion"])
        with self.assertRaisesRegex(ValueError, "Only training"):
            worked_completion(validation[0])

    def test_tampering_prompt_step_or_validation_is_detected(self):
        rows = generate()
        train = [rewrite(r) for r in rows if r["split"] == "train"]
        validation = [r for r in rows if r["split"] == "validation"]
        for field in ("prompt", "calculation_steps", "completion"):
            corrupted = copy.deepcopy(train)
            corrupted[0][field] = []
            self.assertFalse(audit_worked(corrupted, validation)["passed"])
        wrong_validation = copy.deepcopy(validation)
        wrong_validation[0]["answer"] *= 10
        self.assertFalse(audit_worked(train, wrong_validation)["passed"])

    def test_v2_preflight_rejects_changed_generator(self):
        rows = generate()
        train = [rewrite(r) for r in rows if r["split"] == "train"]
        validation = [r for r in rows if r["split"] == "validation"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, data in (("train", train), ("validation", validation)):
                (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
            report = audit_worked(train, validation)
            report.update(files={f"{s}.jsonl": sha256(folder / f"{s}.jsonl") for s in ("train", "validation")},
                          benchmark_screening="completed", benchmark_sha256="fixture",
                          audit_code_sha256=sha256("training/audit.py"), generator_code_sha256=sha256("training/data.py"),
                          worked_code_sha256=sha256("training/worked_data.py"))
            dump_json(folder / "audit.json", report)
            config = json.loads(DEFAULT_CONFIG.read_text())
            self.assertEqual(len(preflight(folder, config)[0]), 160)
            report["worked_code_sha256"] = "stale"
            dump_json(folder / "audit.json", report)
            with self.assertRaisesRegex(ValueError, "generator/auditor"):
                preflight(folder, config)


class AdapterComparisonTests(unittest.TestCase):
    def test_comparison_rejects_changed_prompts_or_base_outputs(self):
        rows = [r for r in generate() if r["split"] == "validation"][:2]
        def fake(messages, mode):
            return {"output": r"\boxed{0}", "generated_tokens": 1, "seconds": .1,
                    "finish_reason": "stop", "error": None, "token_ids": [1], "input_ids_sha256": "same"}
        before = list(evaluate_pairs(rows, fake))
        report = build_report(before, [r["qid"] for r in rows], {})
        report["provenance"] = {"qids": [r["qid"] for r in rows], "validation_sha256": "val",
                                "selected_records_sha256": "cohort"}
        self.assertEqual(compare_reports(report, before, report, before)["identical_base_outputs"], 2)
        changed = copy.deepcopy(before)
        changed[0]["token_ids"] = [2]
        with self.assertRaisesRegex(ValueError, "Base-model token"):
            compare_reports(report, before, report, changed)
        changed = copy.deepcopy(before)
        changed[1]["input_ids_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Prompt input"):
            compare_reports(report, before, report, changed)
        different_budget = copy.deepcopy(report)
        different_budget["provenance"]["effective_generation_config"] = {"max_new_tokens": 1024}
        with self.assertRaisesRegex(ValueError, "effective_generation_config"):
            compare_reports(report, before, different_budget, before)


class WorkedTaskTests(unittest.TestCase):
    def test_task_13_selects_v2_and_never_falls_back_after_failure(self):
        import importlib.util
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location("worked_task_fixture", "scripts/vscode_tasks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results/vscode"
            results.mkdir(parents=True)
            run = root / "results/training/v2"
            run.mkdir(parents=True)
            config = root / "config.json"
            config.write_text(json.dumps({"model_revision": "fixed"}))
            (run / "run.json").write_text(json.dumps({"status": "trained", "data_profile": PROFILE,
                                                      "config": {"model_revision": "fixed"}}))
            pointer = results / "latest_train_worked.json"
            pointer.write_text(json.dumps({"status": "succeeded", "run": "results/training/v2"}))
            experiment = {"model_config": "config.json", "data_dir": "data/worked_v2",
                          "baseline_comparison": "baseline.json"}
            with patch.object(module, "ROOT", root), patch.object(module, "RESULTS", results), \
                    patch.object(module, "worked_experiment", return_value=experiment):
                commands = module.commands("evaluate_worked", results / "output")
                self.assertEqual(len(commands), 2)
                self.assertIn("data/worked_v2", commands[0])
                self.assertIn(str(run), commands[0])
                self.assertIn("training.compare_adapters", commands[1])
                pointer.write_text(json.dumps({"status": "failed", "run": "results/training/v2"}))
                with self.assertRaisesRegex(ValueError, "did not succeed"):
                    module.commands("evaluate_worked", results / "output")


if __name__ == "__main__":
    unittest.main()
