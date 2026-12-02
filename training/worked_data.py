"""Completion-only ablation: identical v1 questions, explicit arithmetic steps."""
import argparse
import copy
import json
import math
from pathlib import Path

from .audit import audit_rows, validate_record
from .data import NA, R, dump_json, generate, read_rows, sha256

PROFILE = "worked-solutions-v2"
SOURCE = Path("data/synthetic_v1")
OUTPUT = Path("data/worked_v2")
SOURCE_HASHES = {
    "train.jsonl": "76d391177e2729da0a95eb1ee3b69b18a3d298087979a27393ef9129b98cd03d",
    "validation.jsonl": "d0b2179f4f6259de04c24bb38686971c050de4e97378a7f9bae51180051804da",
}


def worked_completion(row):
    if row["split"] != "train":
        raise ValueError("Only training completions may be rewritten.")
    f, p = row["family"], row["parameters"]
    steps = []
    def step(label, expression, value, unit):
        steps.append({"name": label, "expression": expression, "value": value, "unit": unit})
    if f == "cell_density":
        edge = p["a"] * 1e-10
        volume = edge ** 3
        mass = p["n"] * p["M"] / NA
        step("Cell edge", f"{p['a']} * 1e-10", edge, "cm")
        step("Cell volume", f"({edge:.10g})^3", volume, "cm^3")
        step("Mass per cell", f"{p['n']} * {p['M']} / {NA:.10g}", mass, "g")
        step("Density", f"({mass:.10g}) / ({volume:.10g})", mass / volume, "g/cm^3")
    elif f == "bragg_spacing":
        angle = math.radians(p["theta"])
        sine = math.sin(angle)
        step("Angle in radians", f"{p['theta']} * pi / 180", angle, "rad")
        step("Sine of the Bragg angle", f"sin({angle:.10g})", sine, "1")
        step("Interplanar spacing", f"{p['wavelength']:.10g} / (2 * {sine:.10g})",
             p["wavelength"] / (2 * sine), "nm")
    elif f == "arrhenius_diffusivity":
        q, rt = p["Q"] * 1000, R * p["T"]
        exponent = -q / rt
        factor = math.exp(exponent)
        step("Activation energy", f"{p['Q']} * 1000", q, "J/mol")
        step("R times T", f"{R:.14g} * {p['T']}", rt, "J/mol")
        step("Dimensionless exponent", f"-{q} / {rt:.10g}", exponent, "1")
        step("Exponential factor", f"exp({exponent:.10g})", factor, "1")
        step("Diffusivity", f"{p['D0']:.10g} * {factor:.10g}", p["D0"] * factor, "m^2/s")
    elif f == "fick_flux":
        length = p["thickness"] * 1e-3
        gradient = (p["c_right"] - p["c_left"]) / length
        step("Slab thickness", f"{p['thickness']:.10g} * 1e-3", length, "m")
        step("Concentration gradient", f"({p['c_right']} - {p['c_left']}) / {length:.10g}", gradient, "mol/m^4")
        step("Flux in positive x", f"-({p['D']:.10g}) * ({gradient:.10g})", -p["D"] * gradient, "mol/(m^2 s)")
    elif f == "axial_extension":
        modulus = p["E"] * 1000
        strain = p["stress"] / modulus
        step("Young modulus", f"{p['E']} * 1000", modulus, "MPa")
        step("Axial strain", f"{p['stress']} / {modulus}", strain, "1")
        step("Extension", f"{strain:.10g} * {p['length']}", strain * p["length"], "mm")
    elif f == "shear_strain":
        modulus = p["G"] * 1000
        step("Shear modulus", f"{p['G']} * 1000", modulus, "MPa")
        step("Engineering shear strain", f"{p['tau']} / {modulus}", p["tau"] / modulus, "1")
    elif f in ("pressure_conversion", "length_conversion"):
        src, dst, factor = {"pressure_conversion": ("MPa", "Pa", 1e6),
                            "length_conversion": ("nm", "m", 1e-9)}[f]
        if p["reverse"]:
            src, dst, factor = dst, src, 1 / factor
        step("Unit scale", f"1 {src} in {dst}", factor, dst)
        step("Converted value", f"{p['value']:.10g} * {factor:.10g}", p["value"] * factor, dst)
    else:
        raise ValueError(f"Not an allowed training family: {f}")
    if not math.isclose(steps[-1]["value"], row["answer"], rel_tol=1e-12, abs_tol=0):
        raise ValueError("Intermediate calculation disagrees with independently audited answer.")
    lines = ["Use consistent units and carry extra digits through the calculation."]
    for item in steps:
        suffix = "" if item["unit"] == "1" else " " + item["unit"]
        lines.append(f"{item['name']}: {item['expression']} = {item['value']:.10g}{suffix}.")
    unit_note = "" if row["answer_unit"] == "1" else " in " + row["answer_unit"]
    lines.append(f"Round only the final result{unit_note}.\n\\boxed{{{row['answer']:.8g}}}")
    return "\n".join(lines), steps


def rewrite(row):
    validate_record(row)
    completion, steps = worked_completion(row)
    result = copy.deepcopy(row)
    result.update(solution_style=PROFILE, calculation_steps=steps,
                  completion=[{"role": "assistant", "content": completion}])
    return result


def audit_worked(train, validation, benchmark=None):
    original = generate(42)
    expected_train = [r for r in original if r["split"] == "train"]
    expected_validation = [r for r in original if r["split"] == "validation"]
    errors = []
    if train != [rewrite(r) for r in expected_train]:
        errors.append("V2 must preserve all 160 v1 training questions and contain exact verified worked completions.")
    if validation != expected_validation:
        errors.append("V2 validation must be identical to the original 40 held-out records.")
    if errors:
        return {"passed": False, "errors": errors}
    # Questions and golds are identical. Reuse the independent inverse-equation
    # and benchmark-overlap audit on the canonical records, after checking v2.
    report = audit_rows(expected_train, validation, benchmark)
    report.update(data_profile=PROFILE, rewritten_completions=160,
                  unchanged_validation_records=40, original_train_sha256=SOURCE_HASHES["train.jsonl"])
    return report


def build(output=OUTPUT, source=SOURCE, benchmark_path=None):
    output, source = Path(output), Path(source)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory; never overwrite experiment data.")
    for name, digest in SOURCE_HASHES.items():
        if sha256(source / name) != digest:
            raise ValueError(f"Original v1 data changed: {name}")
    if benchmark_path is None:
        raise ValueError("A benchmark parquet is required for lexical overlap screening.")
    import pandas as pd
    frame = pd.read_parquet(benchmark_path, columns=["qid", "question"])
    if frame.empty or frame.isna().any().any():
        raise ValueError("Invalid benchmark question table.")
    train = [rewrite(r) for r in read_rows(source / "train.jsonl")]
    validation = read_rows(source / "validation.jsonl")
    report = audit_worked(train, validation, list(frame.itertuples(index=False, name=None)))
    if not report["passed"]:
        raise ValueError(report["errors"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in train), encoding="utf-8")
    (output / "validation.jsonl").write_bytes((source / "validation.jsonl").read_bytes())
    report.update(files={f"{s}.jsonl": sha256(output / f"{s}.jsonl") for s in ("train", "validation")},
                  benchmark_sha256=sha256(benchmark_path),
                  audit_code_sha256=sha256(Path(__file__).with_name("audit.py")),
                  generator_code_sha256=sha256(Path(__file__).with_name("data.py")),
                  worked_code_sha256=sha256(__file__))
    dump_json(output / "audit.json", report)
    dump_json(output / "generation.json", {"data_profile": PROFILE, "source_files": SOURCE_HASHES,
        "files": report["files"], "worked_code_sha256": sha256(__file__),
        "treatment": "completion content only; identical 160 prompts, same order, 40 validation rows byte-for-byte",
        "limitation": "No new template coverage; validation is a development set. Longer targets change supervised-token exposure."})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--benchmark-parquet", type=Path, default=Path("datasets/MatSciBench/MatSciBench.parquet"))
    args = parser.parse_args()
    report = build(args.output, benchmark_path=args.benchmark_parquet)
    print(json.dumps({"status": "passed", "profile": PROFILE, "train": 160, "validation": 40,
                      "benchmark_rows": report["benchmark_rows"], "files": report["files"]}, indent=2))


if __name__ == "__main__":
    main()
