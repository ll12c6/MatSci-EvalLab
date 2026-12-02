"""Compare two MatSciBench runs on the same questions with paired uncertainty."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys


def load_run(manifest_path: Path) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_path = manifest_path.parent / manifest["results_csv"]
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_qid = {row["qid"]: row for row in rows}
    if len(by_qid) != len(rows) or "" in by_qid:
        raise ValueError(f"Duplicate or empty qid in {csv_path}")
    return manifest, by_qid


def _correct(row: dict) -> int:
    value = str(row.get("is_correct", "")).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"Invalid is_correct for qid {row.get('qid')}: {value!r}")
    return int(value == "true")


def compare(
    baseline: tuple[dict, dict[str, dict]],
    candidate: tuple[dict, dict[str, dict]],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    base_manifest, base_rows = baseline
    new_manifest, new_rows = candidate
    for field in ("dataset", "split", "dataset_revision", "dataset_file_sha256", "selected_records_sha256"):
        if base_manifest.get(field) != new_manifest.get(field):
            raise ValueError(f"Run mismatch: {field} differs")
    if set(base_rows) != set(new_rows):
        raise ValueError("Run mismatch: question IDs differ")
    qids = sorted(base_rows)
    if not qids:
        raise ValueError("No questions to compare")
    for qid in qids:
        if base_rows[qid].get("correct_answer") != new_rows[qid].get("correct_answer"):
            raise ValueError(f"Reference answer differs for qid {qid}")
        for field in ("question_type", "difficulty_level", "primary_category"):
            if base_rows[qid].get(field) != new_rows[qid].get(field):
                raise ValueError(f"{field} differs for qid {qid}")

    pairs = [(_correct(base_rows[qid]), _correct(new_rows[qid])) for qid in qids]
    gradable_pairs = [
        (_correct(base_rows[qid]), _correct(new_rows[qid]))
        for qid in qids if str(base_rows[qid].get("correct_answer") or "").strip()
    ]
    deltas = [new - old for old, new in pairs]
    n = len(pairs)
    rng = random.Random(seed)
    boot = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(bootstrap_samples))
    low = boot[int(0.025 * (bootstrap_samples - 1))]
    high = boot[int(0.975 * (bootstrap_samples - 1))]
    grouped = {}
    for field in ("question_type", "difficulty_level", "primary_category"):
        groups = defaultdict(list)
        for qid in qids:
            groups[base_rows[qid].get(field) or "unknown"].append(
                (_correct(base_rows[qid]), _correct(new_rows[qid]))
            )
        grouped[f"by_{field}"] = {
            key: {
                "questions": len(group),
                "baseline_accuracy": sum(old for old, _ in group) / len(group),
                "candidate_accuracy": sum(new for _, new in group) / len(group),
                "accuracy_delta": sum(new - old for old, new in group) / len(group),
            }
            for key, group in sorted(groups.items())
        }
    return {
        "questions": n,
        "baseline_accuracy": sum(old for old, _ in pairs) / n,
        "candidate_accuracy": sum(new for _, new in pairs) / n,
        "accuracy_delta": sum(deltas) / n,
        "missing_reference": n - len(gradable_pairs),
        "gradable_questions": len(gradable_pairs),
        "gradable_accuracy_delta": (
            sum(new - old for old, new in gradable_pairs) / len(gradable_pairs)
            if gradable_pairs else None
        ),
        "paired_bootstrap_95pct_ci": [low, high],
        "candidate_only_correct": sum(old == 0 and new == 1 for old, new in pairs),
        "baseline_only_correct": sum(old == 1 and new == 0 for old, new in pairs),
        "candidate_only_correct_qids": [qid for qid, (old, new) in zip(qids, pairs) if old == 0 and new == 1],
        "baseline_only_correct_qids": [qid for qid, (old, new) in zip(qids, pairs) if old == 1 and new == 0],
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        **grouped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline run manifest JSON")
    parser.add_argument("candidate", type=Path, help="Candidate run manifest JSON")
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        result = compare(
            load_run(args.baseline), load_run(args.candidate),
            bootstrap_samples=args.bootstrap_samples, seed=args.seed,
        )
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"Comparison failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
