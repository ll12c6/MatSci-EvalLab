"""Strict scalar scoring for synthetic validation, separate from MatSciBench grading."""
from collections import Counter
import math
import re
import unicodedata

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
RELATIVE_TOLERANCE = 0.01


def boxed_spans(text):
    spans = []
    for start in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for pos in range(start.end(), len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    spans.append(text[start.end():pos])
                    break
        else:
            spans.append(None)  # An unfinished last box must not fall back to an earlier answer.
    return spans


def scalar(text, depth=0):
    """Whitelist numeric notation; never eval/sympify model output."""
    if text is None or len(text) > 256 or depth > 4:
        return None
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = re.sub(r"\s+", "", text).strip("$")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        text = text.replace(",", "")
    try:
        if re.fullmatch(NUMBER, text):
            value = float(text)
        elif match := re.fullmatch(r"(" + NUMBER + r")(?:\\times|\\cdot|×|\*)10\^\{?([+-]?\d+)\}?", text):
            value = float(match[1]) * 10.0 ** int(match[2])
        elif match := re.fullmatch(r"10\^\{?([+-]?\d+)\}?", text):
            value = 10.0 ** int(match[1])
        elif match := re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", text):
            top, bottom = scalar(match[1], depth + 1), scalar(match[2], depth + 1)
            if top is None or bottom is None or bottom == 0:
                return None
            value = top / bottom
        else:
            return None
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) else None


def grade(text, reference, tolerance=RELATIVE_TOLERANCE):
    spans = boxed_spans(text)
    answer = spans[-1] if spans else None
    value = scalar(answer)
    correct = value is not None and math.isfinite(reference) and (
        value == 0 if reference == 0 else abs(value - reference) / abs(reference) <= tolerance
    )
    return {"final_answer": answer, "parsed_numeric": value, "answer_extracted": value is not None,
            "format_valid": len(spans) == 1 and value is not None, "box_count": len(spans),
            "is_correct": bool(correct)}


def evaluate_pairs(rows, generate):
    """generate receives only prompt messages and model mode, never reference/completion."""
    for index, row in enumerate(rows):
        modes = ("base", "adapter") if index % 2 == 0 else ("adapter", "base")
        for mode in modes:
            try:
                result = generate(row["prompt"], mode)
            except Exception as exc:
                result = {"output": "", "generated_tokens": 0, "seconds": None,
                          "finish_reason": "error", "error": f"{type(exc).__name__}: {exc}"}
            score = grade(result["output"], float(row["answer"]))
            if result.get("error"):
                score["is_correct"] = False
            yield {**result, **score, "qid": row["qid"], "family": row["family"], "topic": row["topic"],
                   "mode": mode, "correct_answer": str(row["answer"])}


def summarize(rows):
    if not rows:
        raise ValueError("No results.")
    return {
        "questions": len(rows), "correct": sum(r["is_correct"] for r in rows),
        "accuracy": sum(r["is_correct"] for r in rows) / len(rows),
        "answer_extraction_rate": sum(r["answer_extracted"] for r in rows) / len(rows),
        "format_valid_rate": sum(r["format_valid"] for r in rows) / len(rows),
        "length_truncations": sum(r["finish_reason"] == "length" for r in rows),
        "generation_failures": sum(bool(r.get("error")) for r in rows),
        "generated_tokens": sum(r["generated_tokens"] for r in rows),
        "generation_seconds": sum(r["seconds"] or 0 for r in rows),
    }


def build_report(rows, expected_qids, cohort):
    from evaluation.compare_runs import compare
    expected = set(expected_qids)
    if not expected or len(expected) != len(expected_qids):
        raise ValueError("Expected question IDs must be nonempty and unique.")
    modes = {}
    for mode in ("base", "adapter"):
        selected = [r for r in rows if r["mode"] == mode]
        if Counter(r["qid"] for r in selected) != Counter({qid: 1 for qid in expected}):
            raise ValueError("Incomplete or duplicate paired results.")
        modes[mode] = selected
    if len(rows) != 2 * len(expected):
        raise ValueError("Unknown or extra model mode.")
    comparison_rows = {}
    for mode, selected in modes.items():
        comparison_rows[mode] = {r["qid"]: {**r, "question_type": "NUM",
                                           "primary_category": r["family"]} for r in selected}
    paired = compare((cohort, comparison_rows["base"]), (cohort, comparison_rows["adapter"]))
    return {
        "scope": "self-authored synthetic validation; NOT MatSciBench test accuracy",
        "grading": {"relative_tolerance": RELATIVE_TOLERANCE, "absolute_tolerance": 0,
                    "answer_policy": "last boxed scalar only; no reference-dependent extraction"},
        "overall": {mode: summarize(selected) for mode, selected in modes.items()},
        "by_family": {
            family: {mode: summarize([r for r in selected if r["family"] == family])
                     for mode, selected in modes.items()}
            for family in sorted({r["family"] for r in rows})
        },
        "paired_comparison": paired,
        "limitations": [
            f"{len(expected)} synthetic questions in {len({r['family'] for r in rows})} held-out template families; limited domain coverage.",
            "Bootstrap resamples questions and does not account for correlations within template families.",
            "Unsupported answer notation is counted as an extraction failure; review raw outputs.",
            "Latency is serial wall time, not a controlled throughput benchmark.",
        ],
    }
