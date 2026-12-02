"""Freeze a text-only, single-scalar MatSciBench transfer cohort before inference."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from .data import SYSTEM, dump_json, sha256
from .budget_diagnostic import cohort_hash
from .validation_metrics import scalar

FORMAT = "matsci-scalar-transfer-v1"
PARQUET_SHA256 = "94b96f0a55b5d58a0f8a9c68799ded8f6627946239e805ac98e060c52399c1ed"
SCOPE = "MatSciBench text-only single-scalar transfer pilot; strict boxed answer and 1% tolerance; NOT full benchmark or paper-comparable score"


def read_benchmark(path):
    # Keep local-GPU evaluation independent of the OpenAI/API utility package.
    import math
    import pandas as pd
    columns = ["qid", "type", "question", "image", "answer", "unit", "number_of_answers", "primary_category"]
    rows = pd.read_parquet(path, columns=columns).to_dict("records")
    for row in rows:
        images = row["image"]
        if images is None or (isinstance(images, float) and math.isnan(images)):
            images = []
        elif hasattr(images, "tolist"):
            images = images.tolist()
        if not isinstance(images, list):
            raise ValueError("Unsupported image field; refusing to treat it as text-only.")
        row["image"] = images
    return rows


def as_evaluation_row(record):
    if record.get("type") != "NUM" or record.get("number_of_answers") != "single" or record.get("image"):
        return None
    answer = scalar(str(record.get("answer", "")))
    if answer is None:
        return None
    question = str(record.get("question", "")).strip()
    if not question:
        return None
    unit = record.get("unit")
    if isinstance(unit, str) and unit.strip():
        question += f"\nThe unit of the answer is {unit.strip()}."
    category = str(record.get("primary_category") or "unknown")
    return {"qid": str(record["qid"]), "family": category, "topic": category,
            "source": "MatSciBench", "split": "test", "answer": answer,
            "reference_text": str(record["answer"]),
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]}


def select_cohort(records, excluded, count_tokens, size=20, seed=42, max_prompt_tokens=1024):
    if size < 1 or max_prompt_tokens < 1:
        raise ValueError("Positive cohort size and prompt length required.")
    eligible, lengths = [], {}
    counts = Counter(total=len(records))
    seen = set()
    for record in records:
        qid = str(record["qid"])
        if qid in seen:
            raise ValueError("Duplicate benchmark qid.")
        seen.add(qid)
        if qid in excluded:
            counts["previously_evaluated"] += 1
            continue
        row = as_evaluation_row(record)
        if row is None:
            counts["not_text_single_scalar"] += 1
            continue
        length = count_tokens(row["prompt"])
        if length > max_prompt_tokens:
            counts["prompt_too_long"] += 1
            continue
        eligible.append(row)
        lengths[qid] = length
    if len(eligible) < size:
        raise ValueError("Insufficient eligible benchmark questions.")
    counts["eligible"] = len(eligible)
    ranked = sorted(eligible, key=lambda r: hashlib.sha256(f"{seed}:{r['qid']}".encode()).hexdigest())
    selected = sorted(ranked[:size], key=lambda r: r["qid"])
    return selected, {r["qid"]: lengths[r["qid"]] for r in selected}, dict(counts)


def previous_benchmark_questions(results=Path("results")):
    excluded, sources = set(), []
    for path in sorted(results.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "qid" not in (reader.fieldnames or []):
                continue
            qids = {str(row["qid"]) for row in reader if row.get("qid")}
        if qids:
            excluded.update(qids)
            sources.append({"path": path.as_posix(), "sha256": sha256(path), "qids": len(qids)})
    return excluded, sources


def load_cohort(path, run):
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("format") != FORMAT or protocol.get("preparation_code_sha256") != sha256(__file__):
        raise ValueError("Unknown or changed benchmark cohort preparation code.")
    if sha256(Path(run) / "run.json") != protocol["training_run_manifest_sha256"]:
        raise ValueError("Transfer pilot must use the frozen V2 adapter.")
    if sha256(protocol["parquet"]) != protocol["parquet_sha256"] or protocol["parquet_sha256"] != PARQUET_SHA256:
        raise ValueError("Benchmark parquet changed.")
    lookup = {str(r["qid"]): r for r in read_benchmark(protocol["parquet"])}
    qids = protocol["qids"]
    if len(qids) != protocol["sample_size"] or len(set(qids)) != len(qids):
        raise ValueError("Invalid frozen question list.")
    if set(qids) & set(protocol["excluded_qids"]):
        raise ValueError("Pilot overlaps previously evaluated benchmark questions.")
    rows = [as_evaluation_row(lookup[qid]) for qid in qids]
    if any(row is None for row in rows) or cohort_hash(rows) != protocol["selected_records_sha256"]:
        raise ValueError("Frozen benchmark records/prompts changed.")
    return protocol, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, default=Path("datasets/MatSciBench/MatSciBench.parquet"))
    parser.add_argument("--output", type=Path, default=Path("training/configs/matsci_transfer_v1.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Cohort already frozen; do not resample after seeing outcomes.")
    if sha256(args.parquet) != PARQUET_SHA256:
        raise ValueError("Unexpected benchmark version.")
    from .validation_eval import verify_inputs
    manifest, _ = verify_inputs(args.run, Path("data/worked_v2"))
    if manifest.get("data_profile") != "worked-solutions-v2":
        raise ValueError("Expected a completed worked-v2 training run.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.run / "adapter", local_files_only=True)
    def count_tokens(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    excluded, sources = previous_benchmark_questions()
    rows, lengths, counts = select_cohort(read_benchmark(args.parquet), excluded, count_tokens)
    protocol = {"format": FORMAT, "scope": SCOPE, "sample_size": 20, "seed": 42,
                "max_prompt_tokens": 1024, "max_new_tokens": 512,
                "selection": "NUM, single, no images, scalar reference supported by fixed grader; exclude previous benchmark CSV qids; <=1024 prompt tokens; SHA256(seed:qid)",
                "training_run": args.run.as_posix(), "training_run_manifest_sha256": sha256(args.run / "run.json"),
                "data_dir": "data/worked_v2", "parquet": args.parquet.as_posix(), "parquet_sha256": PARQUET_SHA256,
                "qids": [r["qid"] for r in rows], "selected_records_sha256": cohort_hash(rows),
                "prompt_tokens": lengths, "selection_counts": counts, "excluded_qids": sorted(excluded),
                "exclusion_sources": sources, "category_counts": dict(Counter(r["family"] for r in rows)),
                "preparation_code_sha256": sha256(__file__),
                "grading": "last boxed scalar, relative tolerance 1%, no absolute tolerance; no reference-dependent extraction",
                "limitation": "Small filtered pilot, not full MatSciBench; lexical auditing does not establish absence of pretraining contamination."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(args.output, protocol)
    print(json.dumps({"status": "cohort_frozen_before_inference", "output": str(args.output),
                      "questions": len(rows), "selection_counts": counts, "category_counts": protocol["category_counts"],
                      "prompt_tokens_min": min(lengths.values()), "prompt_tokens_max": max(lengths.values())}, indent=2))


if __name__ == "__main__":
    main()
