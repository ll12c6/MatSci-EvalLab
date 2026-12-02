"""Compare v1/v2 adapters only after verifying identical evaluation conditions."""
import argparse
import json
from pathlib import Path

from evaluation.compare_runs import compare
from .data import dump_json, sha256
from .generation import validate_source_protocol
from .validation_metrics import build_report, grade


def load_checked(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    provenance = report["provenance"]
    if provenance["status"] != "completed":
        raise ValueError("Comparison requires a completed evaluation without generation failures.")
    validate_source_protocol(provenance, provenance["max_new_tokens"])
    raw = path.parent / "responses.jsonl"
    if sha256(raw) != provenance["responses_sha256"]:
        raise ValueError("Raw response fingerprint changed.")
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    build_report(rows, provenance["qids"], {})
    for row in rows:
        if row.get("error") or grade(row["output"], float(row["correct_answer"]))["is_correct"] != row["is_correct"]:
            raise ValueError("Response error or scoring mismatch.")
    return report, rows


def compare_reports(before, before_rows, after, after_rows):
    left, right = before["provenance"], after["provenance"]
    for key in ("model_id", "model_revision", "validation_sha256", "selected_records_sha256", "qids",
                "precision", "generation_protocol", "effective_generation_config", "grading"):
        a, b = (before.get(key), after.get(key)) if key == "grading" else (left.get(key), right.get(key))
        if a != b:
            raise ValueError(f"Adapter comparison condition mismatch: {key}")
    build_report(before_rows, left["qids"], {})
    build_report(after_rows, right["qids"], {})
    lookup = {(row["qid"], row["mode"]): row for row in before_rows}
    base_equal = 0
    for row in after_rows:
        old = lookup[(row["qid"], row["mode"])]
        if not old.get("input_ids_sha256") or old["input_ids_sha256"] != row.get("input_ids_sha256"):
            raise ValueError("Prompt input token hash differs.")
        if row["mode"] == "base":
            if not old.get("token_ids") or old["token_ids"] != row.get("token_ids"):
                raise ValueError("Base-model token outputs changed across runs; investigate before attributing gains.")
            base_equal += 1
    cohort = {"dataset_file_sha256": left["validation_sha256"],
              "selected_records_sha256": left["selected_records_sha256"]}
    def adapter(rows):
        return {r["qid"]: {**r, "primary_category": r["family"], "question_type": "NUM"}
                for r in rows if r["mode"] == "adapter"}
    result = compare((cohort, adapter(before_rows)), (cohort, adapter(after_rows)))
    result.update(scope="v1 adapter versus v2 adapter on the same synthetic DEVELOPMENT validation set",
                  identical_base_outputs=base_equal,
                  limitation="Template correlation, small sample and developer exposure prevent a final benchmark claim.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file.")
    before, before_rows = load_checked(args.baseline)
    after, after_rows = load_checked(args.candidate)
    result = compare_reports(before, before_rows, after, after_rows)
    result["source_report_sha256"] = {"v1": sha256(args.baseline), "v2": sha256(args.candidate)}
    result["source_reports"] = {"v1": str(args.baseline), "v2": str(args.candidate)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(args.output, result)
    print(f"V1 -> V2: {result['baseline_accuracy']:.1%} -> {result['candidate_accuracy']:.1%}; "
          f"delta={result['accuracy_delta']:+.1%}; gained={result['candidate_only_correct']}; "
          f"lost={result['baseline_only_correct']}; identical_base_outputs={result['identical_base_outputs']}")
    print(f"Adapter comparison: {args.output}")


if __name__ == "__main__":
    main()
