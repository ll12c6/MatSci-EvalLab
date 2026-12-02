"""Fixed, balanced subset and matched-question token-budget comparisons."""
from collections import defaultdict
import hashlib
import json

from .data import sha256
from .generation import validate_source_protocol
from .validation_metrics import build_report, summarize, grade
from evaluation.compare_runs import compare


def select_rows(rows, per_family=None):
    if per_family is None:
        return sorted(rows, key=lambda r: r["qid"])
    if per_family < 1:
        raise ValueError("per_family must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    selected = []
    for family, values in sorted(groups.items()):
        if len(values) < per_family:
            raise ValueError(f"Insufficient examples in family {family}")
        selected.extend(sorted(values, key=lambda r: hashlib.sha256(
            ("42:" + r["qid"]).encode()).hexdigest())[:per_family])
    return sorted(selected, key=lambda r: r["qid"])


def cohort_hash(rows):
    payload = json.dumps(sorted(rows, key=lambda r: r["qid"]), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_source(path, expected, rows, target_budget):
    report = json.loads(path.read_text(encoding="utf-8"))
    provenance = report["provenance"]
    if provenance["status"] != "completed" or provenance["max_new_tokens"] >= target_budget:
        raise ValueError("Source must be a successful evaluation with a lower token budget.")
    validate_source_protocol(provenance, provenance["max_new_tokens"])
    for field, value in expected.items():
        if provenance.get(field) != value:
            raise ValueError(f"Budget source mismatch: {field}")
    response_file = path.parent / "responses.jsonl"
    if sha256(response_file) != provenance["responses_sha256"]:
        raise ValueError("Source responses changed after evaluation.")
    qids = {row["qid"] for row in rows}
    source = [json.loads(line) for line in response_file.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in source if row["qid"] in qids]
    # Also rejects duplicate/missing pairs and reference disagreement across modes.
    build_report(selected, list(qids), {})
    references = {r["qid"]: str(r["answer"]) for r in rows}
    for row in selected:
        if row["correct_answer"] != references[row["qid"]]:
            raise ValueError("Source reference changed.")
        rescored = grade(row["output"], float(row["correct_answer"]))
        if rescored["is_correct"] != row["is_correct"] or rescored["answer_extracted"] != row["answer_extracted"]:
            raise ValueError("Source grading differs; do not mix scoring rules.")
    return report, selected


def budget_report(source_rows, current_rows, cohort, old_budget, new_budget):
    qids = [r["qid"] for r in current_rows if r["mode"] == "base"]
    build_report(source_rows, qids, cohort)
    build_report(current_rows, qids, cohort)
    result = {"questions": len(qids), "source_max_new_tokens": old_budget,
              "target_max_new_tokens": new_budget, "by_mode": {}}
    for mode in ("base", "adapter"):
        before = [r for r in source_rows if r["mode"] == mode]
        after = [r for r in current_rows if r["mode"] == mode]
        result["by_mode"][mode] = {
            "before": summarize(before), "after": summarize(after),
            "paired_comparison": compare((cohort, {r["qid"]: r for r in before}),
                                         (cohort, {r["qid"]: r for r in after})),
        }
    return result
