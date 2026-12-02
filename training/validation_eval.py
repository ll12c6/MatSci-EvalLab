"""Paired generation on synthetic validation or a frozen MatSciBench scalar pilot."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from .data import dump_json, sha256
from .train import load_base, preflight
from .validation_metrics import build_report, evaluate_pairs
from .generation import PROTOCOL, DESCRIPTION, greedy_arguments, repeatability_probe
from .budget_diagnostic import select_rows, cohort_hash, load_source, load_benchmark_source, budget_report


def verify_inputs(run, data_dir):
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "trained":
        raise ValueError("Training has not completed.")
    _, rows, audit = preflight(data_dir, manifest["config"])
    if manifest["data_sha256"] != audit["files"]:
        raise ValueError("Evaluation data differs from the data recorded during training.")
    artifacts = manifest.get("adapter_files", {})
    if not {"adapter_config.json", "adapter_model.safetensors"} <= artifacts.keys():
        raise ValueError("Training manifest does not contain adapter weights/config hashes.")
    for name, expected in artifacts.items():
        if Path(name).name != name or sha256(run / "adapter" / name) != expected:
            raise ValueError(f"Adapter artifact changed: {name}")
    adapter = json.loads((run / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter.get("bias") != "none" or adapter.get("modules_to_save"):
        raise ValueError("This paired baseline requires LoRA with frozen base/bias and no modules_to_save.")
    rows = sorted(rows, key=lambda row: row["qid"])
    return manifest, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--per-family", type=int, help="Fixed hash-ranked examples per template family.")
    parser.add_argument("--budget-source", type=Path, help="Earlier comparison.json for matched-question budget analysis.")
    parser.add_argument("--benchmark-cohort", type=Path, help="Frozen MatSciBench scalar transfer protocol.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("Token budget must be positive.")
    manifest, rows = verify_inputs(args.run, args.data_dir)
    benchmark = None
    if args.benchmark_cohort:
        if args.per_family is not None:
            parser.error("Frozen benchmark pilot cannot be mixed with synthetic subsets.")
        from .benchmark_cohort import load_cohort
        benchmark, rows = load_cohort(args.benchmark_cohort, args.run)
        if benchmark.get("confirmation"):
            from .confirmation_cohort import validate_confirmation
            validate_confirmation(benchmark)
        if args.max_new_tokens != benchmark["max_new_tokens"]:
            parser.error("Use the frozen pilot output budget.")
        if bool(args.budget_source) != bool(benchmark.get("budget_diagnostic")):
            parser.error("Benchmark budget changes require a pinned diagnostic protocol and source.")
    else:
        rows = select_rows(rows, args.per_family)
    selected_hash = cohort_hash(rows)
    source_report, source_rows = None, None
    if args.budget_source:
        expected = {
            "run_manifest_sha256": sha256(args.run / "run.json"),
            "model_id": manifest["config"]["model_id"],
            "model_revision": manifest["resolved_model_revision"],
            "validation_sha256": manifest["data_sha256"]["validation.jsonl"],
            "adapter_files": manifest["adapter_files"],
            "precision": "NF4 weights + BF16 base computation",
            "generation": DESCRIPTION,
            "generation_protocol": PROTOCOL,
        }
        if benchmark:
            source_report, source_rows = load_benchmark_source(
                args.budget_source, expected, rows, args.max_new_tokens, benchmark)
        else:
            source_report, source_rows = load_source(args.budget_source, expected, rows, args.max_new_tokens)
    if args.dry_run:
        print(json.dumps({"status": "paired_eval_preflight_passed", "questions": len(rows),
                          "scope": benchmark["scope"] if benchmark else "synthetic validation",
                          "generations": len(rows) * 2, "max_new_tokens": args.max_new_tokens,
                          "generation_protocol": PROTOCOL, "repeatability_probe_generations": 4,
                          "source_budget": source_report["provenance"]["max_new_tokens"] if source_report else None,
                          "model_revision": manifest["resolved_model_revision"],
                          "validation_sha256": manifest["data_sha256"]["validation.jsonl"]}, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new empty output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "status": "started", "scope": benchmark["scope"] if benchmark else "synthetic validation", "run_manifest_sha256": sha256(args.run / "run.json"),
        "model_id": manifest["config"]["model_id"], "model_revision": manifest["resolved_model_revision"],
        "adapter_files": manifest["adapter_files"],
        "validation_sha256": manifest["data_sha256"]["validation.jsonl"],
        "qids": [row["qid"] for row in rows], "max_new_tokens": args.max_new_tokens,
        "per_family": args.per_family, "selected_records_sha256": selected_hash,
        "budget_source_sha256": sha256(args.budget_source) if args.budget_source else None,
        "precision": "NF4 weights + BF16 base computation",
        "comparison": "one loaded PeftModel, disable_adapter context for baseline",
        "prompt_policy": "validation prompt messages only; reference/completion excluded",
        "generation": DESCRIPTION,
        "generation_protocol": PROTOCOL,
        "code_sha256": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("validation_metrics.py"),
                                                   Path(__file__).with_name("train.py"), Path(__file__).with_name("budget_diagnostic.py"),
                                                   Path(__file__).with_name("generation.py"))},
    }
    if benchmark:
        provenance["benchmark_cohort"] = benchmark
        provenance["benchmark_cohort_sha256"] = sha256(args.benchmark_cohort)
        provenance["evaluation_dataset_sha256"] = benchmark["parquet_sha256"]
        provenance["prompt_policy"] = "question + required unit + fixed system message; answer/solution excluded"
        provenance["code_sha256"]["benchmark_cohort.py"] = sha256(Path(__file__).with_name("benchmark_cohort.py"))
        if benchmark.get("confirmation"):
            provenance["code_sha256"]["confirmation_cohort.py"] = sha256(Path(__file__).with_name("confirmation_cohort.py"))
    dump_json(args.output / "manifest.json", provenance)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer, set_seed
        from .backend import check_backend
        check_backend()
        set_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(args.run / "adapter", local_files_only=True)
        if benchmark:
            lengths = {r["qid"]: len(tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True)) for r in rows}
            if lengths != benchmark["prompt_tokens"] or max(lengths.values()) > benchmark["max_prompt_tokens"]:
                raise ValueError("Benchmark prompt tokenization changed; refusing silent truncation.")
        base = load_base(manifest["config"]["model_id"], manifest["resolved_model_revision"])
        model = PeftModel.from_pretrained(base, args.run / "adapter", is_trainable=False)
        model.eval()
        generation_args, effective = greedy_arguments(model, tokenizer, args.max_new_tokens)
        provenance["effective_generation_config"] = effective
        provenance["model_default_generation_config"] = model.generation_config.to_dict()
        if source_report is not None:
            source_config = dict(source_report["provenance"]["effective_generation_config"])
            current_config = dict(effective)
            for values in (source_config, current_config):
                values.pop("max_new_tokens", None)
            if source_config != current_config:
                raise ValueError("Budget source effective generation settings differ.")
        print(f"Effective decoding: greedy_search; do_sample={effective['do_sample']}; "
              f"num_beams={effective['num_beams']}; protocol={PROTOCOL}", flush=True)
        provenance["packages"] = {p: importlib.metadata.version(p) for p in
                                  ("torch", "transformers", "peft", "bitsandbytes")}
        provenance["gpu"] = torch.cuda.get_device_name(0)
        if benchmark and source_report is not None:
            source = source_report["provenance"]
            if provenance["packages"] != source["packages"] or provenance["gpu"] != source["gpu"]:
                raise ValueError("Benchmark budget diagnostic requires the same software versions and GPU.")
        dump_json(args.output / "manifest.json", provenance)

        def generate(messages, mode, options=None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            context = model.disable_adapter() if mode == "base" else nullcontext()
            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                with context, torch.inference_mode():
                    if any(module.training for module in model.modules()):
                        raise RuntimeError("Model contains modules in training mode during evaluation.")
                    generated = model.generate(**inputs, **(generation_args if options is None else options))
                torch.cuda.synchronize()
            except Exception:
                torch.cuda.empty_cache()
                raise
            seconds = time.perf_counter() - start
            ids = generated[0, inputs["input_ids"].shape[1]:]
            ended = bool(len(ids)) and ids[-1].item() == tokenizer.eos_token_id
            return {"output": tokenizer.decode(ids, skip_special_tokens=True),
                    "generated_tokens": len(ids), "seconds": seconds, "token_ids": ids.tolist(),
                    "input_ids_sha256": hashlib.sha256(json.dumps(inputs["input_ids"].tolist()).encode()).hexdigest(),
                    "finish_reason": "stop" if ended else "length", "error": None}

        probe_args, _ = greedy_arguments(model, tokenizer, 64)
        probe = repeatability_probe(lambda messages, mode: generate(messages, mode, probe_args), rows[0]["prompt"])
        probe["qid"] = rows[0]["qid"]
        dump_json(args.output / "repeatability.json", probe)
        provenance["repeatability_sha256"] = sha256(args.output / "repeatability.json")
        if not probe["passed"]:
            raise RuntimeError("Repeated greedy output differs; inspect repeatability.json before scoring.")
        print("Repeatability probe: passed (base + adapter; 64-token prefixes)", flush=True)
        results = []
        with (args.output / "responses.jsonl").open("w", encoding="utf-8") as stream:
            for result in evaluate_pairs(rows, generate):
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"[{len(results)}/{len(rows)*2}] {result['mode']} {result['qid']} "
                      f"correct={result['is_correct']} finish={result['finish_reason']}", flush=True)
        cohort = {"dataset": "synthetic-materials-v1", "split": "validation",
                  "dataset_file_sha256": provenance["validation_sha256"],
                  "selected_records_sha256": selected_hash}
        if benchmark:
            cohort.update(dataset="MatSciBench", split="test", dataset_file_sha256=benchmark["parquet_sha256"])
        report = build_report(results, provenance["qids"], cohort)
        if benchmark:
            report["scope"] = benchmark["scope"]
            report["by_category"] = report.pop("by_family")
            report["limitations"] = [benchmark["limitation"],
                "Strict scalar grading differs from the upstream benchmark grader; do not compare to paper scores.",
                f"One filtered {len(rows)}-question cohort and one training seed; uncertainty and category coverage are limited.",
                "Serial latency is not a controlled throughput benchmark."]
        if source_rows is not None:
            report["budget_comparison"] = budget_report(
                source_rows, results, cohort, source_report["provenance"]["max_new_tokens"], args.max_new_tokens)
            report["limitations"].append("Post-pilot budget diagnostic on already inspected questions; not a new held-out test.")
            if not report["budget_comparison"]["token_prefix_check"]["passed"]:
                report["limitations"].append("Output prefixes changed or were unavailable; do not attribute score changes solely to output budget.")
        failed = any(row.get("error") for row in results)
        provenance["status"] = "completed_with_errors" if failed else "completed"
        provenance["responses_sha256"] = sha256(args.output / "responses.jsonl")
        report["provenance"] = provenance
        dump_json(args.output / "comparison.json", report)
        dump_json(args.output / "manifest.json", provenance)
        for mode, stats in report["overall"].items():
            print(f"{mode}: {stats['correct']}/{stats['questions']} correct; "
                  f"extracted={stats['answer_extraction_rate']:.1%}; truncations={stats['length_truncations']}")
        if "budget_comparison" in report:
            for mode, stats in report["budget_comparison"]["by_mode"].items():
                print(f"Matched {len(rows)} questions, {mode}: "
                      f"{source_report['provenance']['max_new_tokens']} tokens {stats['before']['correct']}/{len(rows)} -> "
                      f"{args.max_new_tokens} tokens {stats['after']['correct']}/{len(rows)}")
        if "budget_comparison" in report:
            prefix = report["budget_comparison"]["token_prefix_check"]
            matched = sum(v["matched"] for v in prefix["by_mode"].values())
            print(f"Budget token-prefix check: {matched}/{len(results)} matched; passed={prefix['passed']}")
        print(f"Report: {args.output / 'comparison.json'}")
        if failed:
            raise SystemExit("Generation failures were retained in the report; inspect responses.jsonl.")
    except (Exception, KeyboardInterrupt) as exc:
        provenance.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        dump_json(args.output / "manifest.json", provenance)
        raise


if __name__ == "__main__":
    main()
