"""Validate numerical exercises and screen for lexical benchmark overlap."""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
import unicodedata

from .data import FAMILIES, SYSTEM, NA, R, KB_EV, dump_json, read_rows, render, sha256

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
BOX = re.compile(r"\\boxed\{([^{}]+)\}")


def normalize(text, mask_numbers=False):
    text = unicodedata.normalize("NFKC", text).lower()
    if mask_numbers:
        text = NUMBER.sub(" number ", text)
    return " ".join(re.findall(r"\w+", text))


def shingles(text):
    words = normalize(text, True).split()
    return set(zip(words, words[1:], words[2:]))


def similarity(left, right):
    return len(left & right) / len(left | right) if left or right else 0.0


def check_physics(family, p, y):
    """Inverse identities independent of forward answer calculation."""
    if not math.isfinite(y) or y <= 0:
        raise ValueError("Answer must be positive and finite for these parameter domains.")
    if family == "cell_density":
        left, right = y * (p["a"] * 1e-10) ** 3 * NA, p["n"] * p["M"]
    elif family == "bragg_spacing":
        left, right = 2 * y * math.sin(math.radians(p["theta"])), p["wavelength"]
    elif family == "vacancy_fraction":
        left, right = -math.log(y) * KB_EV * p["T"], p["Q"]
        if y >= 1:
            raise ValueError("Vacancy fraction is not dilute.")
    elif family == "arrhenius_diffusivity":
        left, right = math.log(p["D0"] / y) * R * p["T"] / 1000, p["Q"]
    elif family == "fick_flux":
        left, right = y * p["thickness"] * 1e-3 / p["D"] + p["c_right"], p["c_left"]
    elif family == "rms_displacement":
        left, right = (y * 1e-6) ** 2 / (2 * p["D"]), p["time"]
    elif family == "axial_extension":
        left, right = y / p["length"] * p["E"] * 1000, p["stress"]
    elif family == "shear_strain":
        left, right = y * p["G"] * 1000, p["tau"]
    elif family == "elastic_energy":
        left, right = math.sqrt(2 * p["E"] * 1e9 * y) / 1e6, p["stress"]
    else:
        # Convert both values to SI, independently of the generator's conversion factor.
        scales = {
            "pressure_conversion": (1e6, 1.0),
            "length_conversion": (1e-9, 1.0),
            "diffusivity_conversion": (1e-4, 1.0),
        }
        source, target = scales[family]
        if p["reverse"]:
            source, target = target, source
        left, right = y * target, p["value"] * source
    if not math.isclose(left, right, rel_tol=2e-6, abs_tol=0):
        raise ValueError(f"Physical identity failed: {left} != {right}")


def validate_record(row):
    family, p = row["family"], row["parameters"]
    topic, split = FAMILIES[family]
    if (row["topic"], row["split"]) != (topic, split):
        raise ValueError("Family assigned to wrong topic/split.")
    question, completion, _, unit = render(family, p)
    if row["source"] != "self_authored_programmatic":
        raise ValueError("Unexpected provenance.")
    if row["prompt"] != [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]:
        raise ValueError("Prompt does not match recorded parameters.")
    if row["completion"] != [{"role": "assistant", "content": completion}]:
        raise ValueError("Worked solution does not match recorded parameters.")
    if row["answer_unit"] != unit:
        raise ValueError("Incorrect answer unit.")
    boxed = BOX.findall(row["completion"][0]["content"])
    if len(boxed) != 1:
        raise ValueError("Expected exactly one boxed answer.")
    y = float(boxed[0])
    if not math.isclose(y, row["answer"], rel_tol=1e-7, abs_tol=0):
        raise ValueError("Stored answer and displayed answer differ.")
    check_physics(family, p, y)


def audit_rows(train, validation, benchmark=None, threshold=0.5):
    errors = []
    rows = train + validation
    for split, split_rows in (("train", train), ("validation", validation)):
        if not split_rows:
            errors.append(f"{split}: empty split")
        for row in split_rows:
            try:
                validate_record(row)
                if row["split"] != split:
                    raise ValueError("Record stored in the wrong split file.")
            except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
                errors.append(f"{row.get('qid', '<missing>')}: {exc}")
    ids = [r.get("qid") for r in rows]
    if any(not qid for qid in ids) or len(ids) != len(set(ids)):
        errors.append("Missing or duplicate qid.")
    overlap = {r.get("family") for r in train} & {r.get("family") for r in validation}
    if overlap:
        errors.append(f"Families cross splits: {sorted(overlap)}")
    # Do not continue parsing malformed messages after a structural failure.
    if errors:
        return {"passed": False, "errors": errors, "total": len(rows)}
    questions = [r["prompt"][-1]["content"] for r in rows]
    normalized = [normalize(q) for q in questions]
    if len(normalized) != len(set(normalized)):
        errors.append("Duplicate question after normalization.")
    split_matches = []
    for a in train:
        for b in validation:
            score = similarity(shingles(a["prompt"][-1]["content"]), shingles(b["prompt"][-1]["content"]))
            if score >= threshold:
                split_matches.append({"train_qid": a["qid"], "validation_qid": b["qid"], "score": score})
    if split_matches:
        errors.append("Cross-split near-duplicate candidates require review.")
    matches = []
    if benchmark is not None:
        prepared = [(str(qid), normalize(str(q)), shingles(str(q))) for qid, q in benchmark]
        for row, question in zip(rows, questions):
            exact, grams = normalize(question), shingles(question)
            for qid, b_exact, b_grams in prepared:
                score = similarity(grams, b_grams)
                if exact == b_exact or score >= threshold:
                    matches.append({"synthetic_qid": row["qid"], "benchmark_qid": qid,
                                    "exact": exact == b_exact, "score": score})
        if matches:
            errors.append("Benchmark overlap candidates require review before training.")
    return {
        "passed": not errors, "errors": errors, "total": len(rows),
        "counts": dict(Counter(r["split"] for r in rows)),
        "topics": dict(Counter(r["topic"] for r in rows)),
        "families": dict(Counter(r["family"] for r in rows)),
        "family_overlap": sorted(overlap),
        "cross_split_candidates": split_matches,
        "benchmark_screening": "completed" if benchmark is not None else "not_run",
        "benchmark_rows": len(benchmark) if benchmark is not None else None,
        "benchmark_candidates": matches,
        "near_duplicate_method": "Jaccard of number-masked word trigrams, question only",
        "near_duplicate_threshold": threshold,
        "limitations": [
            "Lexical screening cannot rule out semantic overlap or pretraining contamination.",
            "Synthetic template coverage is narrow; validation is not a broad materials benchmark.",
            "Numerical identities do not constitute independent expert review of all problem assumptions.",
        ],
    }


def audit_directory(directory, benchmark_path=None):
    directory = Path(directory)
    benchmark = None
    if benchmark_path is not None:
        import pandas as pd
        frame = pd.read_parquet(benchmark_path, columns=["qid", "question"])
        if frame.empty or frame["qid"].isna().any() or frame["question"].isna().any():
            raise ValueError("Benchmark is empty or contains missing qid/question.")
        benchmark = list(frame.itertuples(index=False, name=None))
    report = audit_rows(read_rows(directory / "train.jsonl"), read_rows(directory / "validation.jsonl"), benchmark)
    report["files"] = {f"{s}.jsonl": sha256(directory / f"{s}.jsonl") for s in ("train", "validation")}
    report["benchmark_sha256"] = sha256(benchmark_path) if benchmark_path else None
    report["audit_code_sha256"] = sha256(__file__)
    report["generator_code_sha256"] = sha256(Path(__file__).with_name("data.py"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--benchmark-parquet", type=Path)
    args = parser.parse_args()
    report = audit_directory(args.data_dir, args.benchmark_parquet)
    dump_json(args.data_dir / "audit.json", report)
    print(f"Audit passed={report['passed']}; total={report['total']}; benchmark={report.get('benchmark_screening')}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
