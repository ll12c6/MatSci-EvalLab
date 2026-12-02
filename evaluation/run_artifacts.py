"""Deterministic sampling and compact provenance for benchmark runs."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def select_samples(entries: list[dict[str, Any]], size: int | None, seed: int) -> list[dict[str, Any]]:
    """Choose the same question IDs regardless of dataset iteration order."""
    qids = [str(entry.get("qid") or "") for entry in entries]
    if "" in qids or len(set(qids)) != len(qids):
        raise ValueError("Dataset has missing or duplicate qid values")
    if size is None:
        return list(entries)
    if size < 1:
        raise ValueError("sample_size must be positive")

    ranked = sorted(
        entries,
        key=lambda entry: (
            hashlib.sha256(f"{seed}\0{entry.get('qid', '')}".encode("utf-8")).digest(),
            str(entry.get("qid", "")),
        ),
    )
    return ranked[:size]


def selected_records_sha256(entries: list[dict[str, Any]]) -> str:
    """Hash evaluation-relevant text fields and image counts, independent of row order."""
    fields = (
        "qid", "type", "question", "answer", "unit", "number_of_answers",
        "difficulty_level", "primary_category", "source", "original_qid",
    )
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda row: str(row.get("qid", ""))):
        record = {field: _as_text(entry.get(field)) for field in fields}
        record["image_count"] = len(entry.get("image") or [])
        digest.update(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def code_sha256(root: Path) -> str:
    """Fingerprint evaluator source even when the working tree has no commit."""
    digest = hashlib.sha256()
    for folder in ("evaluation", "methods", "utils"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_response(
    entry: dict[str, Any], result: dict[str, Any] | None, error: str | None = None,
) -> dict[str, Any]:
    """Keep every attempted question, including model and method failures."""
    row = dict(result or {})
    defaults = {
        "qid": entry.get("qid", ""),
        "question_type": entry.get("type", ""),
        "question": entry.get("question", ""),
        "correct_answer": _as_text(entry.get("answer")),
        "correct_solution": entry.get("solution", ""),
        "unit": entry.get("unit", ""),
        "number_of_answers": entry.get("number_of_answers", ""),
        "domain": entry.get("domain", entry.get("primary_category", "")),
        "difficulty_level": entry.get("difficulty_level", ""),
        "primary_category": entry.get("primary_category", ""),
        "image_count": len(entry.get("image") or []),
        "full_output": "",
        "final_answer": "",
        "new_token_nums": 0,
        "finish_reason": None,
        "was_truncated": False,
    }
    for key, value in defaults.items():
        row.setdefault(key, value)
    # Some upstream methods return empty reference fields on exceptions.
    for key in ("qid", "question_type", "correct_answer", "correct_solution", "unit", "number_of_answers"):
        if row.get(key) in (None, ""):
            row[key] = defaults[key]
    row["reference_present"] = bool(str(row["correct_answer"]).strip())
    row["has_image"] = bool(row["image_count"])
    if error:
        row["error"] = error
    if row.get("error"):
        row["status"] = "generation_error"
    elif not row.get("full_output"):
        row["status"] = "empty_response"
    else:
        row["status"] = "generated"
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use all attempted questions as the accuracy denominator."""
    def metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(group)
        correct = sum(str(row.get("is_correct", "")).lower() == "true" for row in group)
        answered = sum(bool(str(row.get("final_answer") or "").strip()) for row in group)
        failures = sum(row.get("status") != "generated" for row in group)
        truncations = sum(row.get("was_truncated") is True for row in group)
        gradable = [row for row in group if row.get("reference_present", True)]
        gradable_correct = sum(str(row.get("is_correct", "")).lower() == "true" for row in gradable)
        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else None,
            "missing_reference": total - len(gradable),
            "gradable_total": len(gradable),
            "gradable_accuracy": gradable_correct / len(gradable) if gradable else None,
            "answered": answered,
            "answer_rate": answered / total if total else None,
            "generation_failures": failures,
            "length_truncations": truncations,
        }

    result: dict[str, Any] = {"overall": metrics(rows)}
    for field in ("question_type", "difficulty_level", "primary_category"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(field) or "unknown")].append(row)
        result[f"by_{field}"] = {key: metrics(groups[key]) for key in sorted(groups)}
    return result
