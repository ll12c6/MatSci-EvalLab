"""Audit MatSciBench dataset integrity before a model evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import json

from evaluation.run_artifacts import selected_records_sha256
from utils.eval_data import load_eval_data


def audit(entries: list[dict]) -> dict:
    qids = [str(entry.get("qid") or "") for entry in entries]
    counts = Counter(qids)
    missing_reference = [
        qid for qid, entry in zip(qids, entries)
        if entry.get("answer") is None or not str(entry["answer"]).strip()
    ]
    return {
        "questions": len(entries),
        "selected_records_sha256": selected_records_sha256(entries),
        "missing_qid_rows": sum(not qid for qid in qids),
        "duplicate_qids": sorted(qid for qid, count in counts.items() if qid and count > 1),
        "missing_reference_qids": missing_reference,
        "with_images": sum(bool(entry.get("image")) for entry in entries),
        "by_type": dict(sorted(Counter(str(entry.get("type") or "unknown") for entry in entries).items())),
        "by_difficulty": dict(sorted(Counter(str(entry.get("difficulty_level") or "unknown") for entry in entries).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="JunkaiZ/MatSciBench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset_revision", default=None)
    args = parser.parse_args()
    entries = load_eval_data(args.dataset, args.split, args.dataset_revision)
    print(json.dumps(audit(entries), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
