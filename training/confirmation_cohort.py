"""Freeze a 60-question confirmation set after the exploratory transfer pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .benchmark_cohort import (FORMAT, PARQUET_SHA256, previous_benchmark_questions,
                               read_benchmark, select_cohort)
from .budget_diagnostic import cohort_hash
from .data import dump_json, sha256
from .generation import validate_source_protocol

CONFIRMATION = "matsci-confirmation-60-v1"
SIZE = 60
BUDGET = 1024


def prior_questions(results=Path("results")):
    """Exclude whole prior cohorts, including failed/partial attempts, without using scores."""
    excluded, sources = previous_benchmark_questions(results)
    for path in sorted(Path(results).rglob("manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        cohort = manifest.get("benchmark_cohort", {})
        if cohort.get("format") != FORMAT:
            continue
        qids = set(cohort["qids"]) | set(manifest.get("qids", []))
        if not qids or not all(isinstance(qid, str) and qid for qid in qids):
            raise ValueError("Invalid historical benchmark question IDs.")
        excluded.update(qids)
        sources.append({"path": path.as_posix(), "sha256": sha256(path),
                        "qids": len(qids), "kind": "benchmark_manifest",
                        "status": manifest.get("status", "unknown")})
    return excluded, sources


def read_source(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    provenance = report["provenance"]
    if provenance["status"] != "completed" or provenance["max_new_tokens"] != BUDGET:
        raise ValueError("Confirmation requires the completed 1024-token pilot.")
    if not report.get("budget_comparison", {}).get("token_prefix_check", {}).get("passed"):
        raise ValueError("Pilot output prefixes must have been verified.")
    validate_source_protocol(provenance, BUDGET)
    if sha256(Path(path).parent / "responses.jsonl") != provenance["responses_sha256"]:
        raise ValueError("Pilot response evidence changed.")
    return report


def validate_confirmation(protocol):
    detail = protocol["confirmation"]
    if detail.get("format") != CONFIRMATION or detail.get("code_sha256") != sha256(__file__):
        raise ValueError("Confirmation preparation code changed.")
    source_path = Path(detail["source_report"])
    if sha256(source_path) != detail["source_report_sha256"]:
        raise ValueError("Confirmation source report changed.")
    source = read_source(source_path)["provenance"]
    if (protocol["sample_size"] != SIZE or len(protocol["qids"]) != SIZE
            or protocol["max_new_tokens"] != BUDGET
            or protocol["training_run_manifest_sha256"] != source["run_manifest_sha256"]
            or protocol["parquet_sha256"] != source["evaluation_dataset_sha256"]):
        raise ValueError("Confirmation model, data, sample size or budget changed.")
    if (not set(source["qids"]) <= set(protocol["excluded_qids"])
            or set(protocol["qids"]) & set(protocol["excluded_qids"])):
        raise ValueError("Confirmation overlaps prior benchmark questions.")
    for evidence in protocol["exclusion_sources"]:
        if sha256(evidence["path"]) != evidence["sha256"]:
            raise ValueError("Historical exclusion evidence changed.")
    for name in ("validation_metrics.py", "generation.py", "train.py", "benchmark_cohort.py"):
        if source["code_sha256"].get(name) != sha256(Path(__file__).with_name(name)):
            raise ValueError(f"Frozen confirmation scoring/model/prompt code changed: {name}")


def freeze(source_path, output, results=Path("results")):
    if output.exists():
        raise ValueError("Confirmation already frozen; do not resample after observing outcomes.")
    source = read_source(source_path)["provenance"]
    previous = source["benchmark_cohort"]
    from .validation_eval import verify_inputs
    run = Path(previous["training_run"])
    manifest, _ = verify_inputs(run, Path(previous["data_dir"]))
    if (sha256(run / "run.json") != source["run_manifest_sha256"]
            or manifest["data_profile"] != "worked-solutions-v2"):
        raise ValueError("Confirmation must reuse the frozen V2 adapter.")
    parquet = Path(previous["parquet"])
    if sha256(parquet) != PARQUET_SHA256:
        raise ValueError("Benchmark parquet changed.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(run / "adapter", local_files_only=True)
    def count_tokens(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    excluded, sources = prior_questions(results)
    if not set(source["qids"]) <= excluded:
        raise ValueError("History scan missed the exploratory pilot.")
    rows, lengths, counts = select_cohort(read_benchmark(parquet), excluded, count_tokens,
                                          size=SIZE, seed=42, max_prompt_tokens=1024)
    protocol = {"format": FORMAT,
                "scope": "MatSciBench 60-question local confirmation; text-only single-scalar; fixed 1024-token budget; NOT full benchmark or paper-comparable score",
                "sample_size": SIZE, "seed": 42, "max_prompt_tokens": 1024, "max_new_tokens": BUDGET,
                "selection": "Same eligibility as pilot; exclude all historical benchmark CSV and manifest qids, including partial runs; SHA256(42:qid), no outcome-based selection",
                "training_run": run.as_posix(), "training_run_manifest_sha256": sha256(run / "run.json"),
                "data_dir": previous["data_dir"], "parquet": parquet.as_posix(), "parquet_sha256": PARQUET_SHA256,
                "qids": [r["qid"] for r in rows], "selected_records_sha256": cohort_hash(rows),
                "prompt_tokens": lengths, "selection_counts": counts, "excluded_qids": sorted(excluded),
                "exclusion_sources": sources, "category_counts": dict(Counter(r["family"] for r in rows)),
                "preparation_code_sha256": sha256(Path(__file__).with_name("benchmark_cohort.py")),
                "grading": previous["grading"],
                "limitation": "One fixed local confirmation cohort and one training seed; filtered scalar/text coverage, category imbalance and unknown pretraining exposure limit generalization.",
                "confirmation": {"format": CONFIRMATION, "code_sha256": sha256(__file__),
                                 "source_report": source_path.as_posix(), "source_report_sha256": sha256(source_path),
                                 "policy": "Freeze V2, 1024 tokens, prompts and grader before new inference; report all 60 outcomes, no post-score replacement or pooling with pilot."}}
    validate_confirmation(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(output, protocol)
    print(json.dumps({"status": "confirmation_frozen_before_generation", "output": str(output),
                      "questions": SIZE, "excluded_prior_qids": len(excluded), "selection_counts": counts,
                      "category_counts": protocol["category_counts"], "max_prompt_tokens": max(lengths.values())},
                     indent=2))
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("training/configs/matsci_confirmation_v1.json"))
    args = parser.parse_args()
    freeze(args.source, args.output)


if __name__ == "__main__":
    main()
