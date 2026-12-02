"""Fixed, balanced subset and matched-question token-budget comparisons."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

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
    result["token_prefix_check"] = token_prefix_report(source_rows, current_rows)
    return result


def load_benchmark_source(path, expected, rows, target_budget, protocol):
    """Require a pinned earlier pilot with identical cohort, prompts, and scoring."""
    detail = protocol.get("budget_diagnostic", {})
    if (not detail or Path(detail["source_report"]).resolve() != path.resolve()
            or sha256(path) != detail["source_report_sha256"]):
        raise ValueError("Benchmark budget source is missing or changed.")
    expected = {**expected, "evaluation_dataset_sha256": protocol["parquet_sha256"],
                "selected_records_sha256": protocol["selected_records_sha256"],
                "qids": protocol["qids"], "scope": protocol["scope"]}
    report, source = load_source(path, expected, rows, target_budget)
    previous = report["provenance"]
    if (previous["max_new_tokens"] != detail["source_max_new_tokens"]
            or previous.get("benchmark_cohort_sha256") != detail["source_cohort_sha256"]
            or target_budget != protocol["max_new_tokens"]):
        raise ValueError("Benchmark budget protocol does not match the pinned pilot.")
    unchanged = dict(protocol)
    unchanged.pop("budget_diagnostic")
    unchanged["max_new_tokens"] = previous["max_new_tokens"]
    if unchanged != previous.get("benchmark_cohort"):
        raise ValueError("Budget diagnostic changed the cohort, prompts, or selection protocol.")
    for name in ("validation_metrics.py", "generation.py", "train.py", "benchmark_cohort.py"):
        if previous["code_sha256"].get(name) != sha256(Path(__file__).with_name(name)):
            raise ValueError(f"Budget source scoring/model/prompt code changed: {name}")
    for row in source:
        if (not row.get("token_ids") or not row.get("input_ids_sha256")
                or len(row["token_ids"]) != row["generated_tokens"]
                or (row["finish_reason"] == "length"
                    and len(row["token_ids"]) != previous["max_new_tokens"])):
            raise ValueError("Budget source lacks valid token-prefix evidence.")
    return report, source


def token_prefix_report(source_rows, current_rows):
    """Check every same-mode output, including unchanged EOS-completed outputs."""
    lookup = {(r["mode"], r["qid"]): r for r in source_rows}
    result = {"by_mode": {}, "scope": "same-device rerun; checks observed token prefixes, not a determinism guarantee"}
    for mode in ("base", "adapter"):
        current = [r for r in current_rows if r["mode"] == mode]
        matched, unavailable, mismatches = 0, [], []
        for row in current:
            before = lookup[(mode, row["qid"])]
            old, new = before.get("token_ids"), row.get("token_ids")
            if not old or not new or not before.get("input_ids_sha256") or not row.get("input_ids_sha256"):
                unavailable.append(row["qid"])
                continue
            same = before["input_ids_sha256"] == row["input_ids_sha256"]
            if before["finish_reason"] == "stop":
                same = same and old == new and row["finish_reason"] == "stop"
            else:
                same = same and old == new[:len(old)]
            if same:
                matched += 1
            else:
                mismatches.append(row["qid"])
        result["by_mode"][mode] = {"questions": len(current), "matched": matched,
                                  "unavailable_qids": unavailable, "mismatched_qids": mismatches}
    result["passed"] = all(v["matched"] == v["questions"] and v["questions"] > 0
                           for v in result["by_mode"].values())
    return result
