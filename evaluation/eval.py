import argparse
import concurrent.futures
import csv
from functools import partial
import importlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from tqdm import tqdm

from evaluation.model_registry import (
    FORMULA_JUDGE_MODEL,
    ModelConfig,
    configure_openai_compatible_client,
    get_api_key,
    get_model_config,
    multimodal_model_names,
)
from evaluation.run_artifacts import code_sha256, file_sha256, normalize_response, select_samples, selected_records_sha256, summarize
from utils.eval_data import load_eval_data
from utils.image_inputs import image_count


METHOD_NAMES = ("base", "verified", "answer_first", "tool", "correction", "consistency")
METHOD_IMPORTS = {
    "base": ("methods.base", "base"),
    "verified": ("methods.verified", "verified"),
    "answer_first": ("methods.answer_first", "answer_first"),
    "tool": ("methods.tool_augmentation", "tool_augmentation"),
    "correction": ("methods.self_correction", "self_correction"),
    "consistency": ("methods.self_consistency", "self_consistency"),
}

# Kept for analysis scripts that import this symbol.
MULTIMODAL_MODELS = multimodal_model_names()


def parse_args():
    parser = argparse.ArgumentParser(description="Run MatSciBench evaluation.")
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Model registry key from evaluation/model_registry.py.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.0, or 0.6 for consistency).",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=8192,
        help="Maximum tokens to generate.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="base",
        choices=METHOD_NAMES,
        help="Prompting method to evaluate.",
    )
    parser.add_argument(
        "--llm_judge",
        action="store_true",
        help="Also run the LLM judge for FORMULA questions. The rule judge always runs.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of parallel model requests.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/evaluation",
        help="Output directory for results.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Optional number of filtered samples to select by stable seeded hash.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Stable sampling seed.")
    parser.add_argument("--dataset", default="JunkaiZ/MatSciBench", help="Hugging Face dataset ID or local parquet path.")
    parser.add_argument("--split", default="test", help="Hugging Face dataset split.")
    parser.add_argument("--dataset_revision", default=None, help="Hugging Face commit SHA for a pinned dataset.")
    parser.add_argument("--endpoint_url", default=None, help="OpenAI-compatible local or custom API base URL.")
    parser.add_argument("--served_model", default=None, help="Model name expected by the custom endpoint.")
    parser.add_argument("--model_file", default=None, help="Optional local model file to hash for provenance.")
    parser.add_argument("--api_key_env", default=None, help="API key environment variable for a custom endpoint.")
    parser.add_argument("--multimodal", action="store_true", help="Custom endpoint supports image inputs.")
    parser.add_argument("--judge_workers", type=int, default=8, help="Parallel rule/LLM judge workers.")
    parser.add_argument("--consistency_samples", type=int, default=4, help="Samples per question for consistency.")
    return parser.parse_args()


def load_method(method_name):
    module_name, function_name = METHOD_IMPORTS[method_name]
    return getattr(importlib.import_module(module_name), function_name)


def filter_data(data, method_name, is_multimodal):
    if method_name in {"tool", "correction"}:
        filtered = [entry for entry in data if image_count(entry) == 0]
        print(f"{method_name}: using {len(filtered)}/{len(data)} text-only questions.")
        return filtered
    if not is_multimodal:
        filtered = [entry for entry in data if image_count(entry) == 0]
        print(f"Text-only model: using {len(filtered)}/{len(data)} questions without images.")
        return filtered
    print(f"Multimodal model: using all {len(data)} questions.")
    return data


def run_model_requests(entries, method, model_name, max_tokens, temperature, is_multimodal, num_workers):
    responses = [None] * len(entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_index = {
            executor.submit(
                method,
                entry,
                model_name,
                max_tokens,
                temperature,
                is_multimodal,
            ): index
            for index, entry in enumerate(entries)
        }

        for future in tqdm(
            concurrent.futures.as_completed(future_to_index),
            total=len(future_to_index),
            desc="Generating answers",
        ):
            index = future_to_index[future]
            try:
                result = future.result()
            except Exception as exc:
                entry = entries[index]
                print(f"Error processing question {entry.get('qid', 'unknown')}: {exc}")
                responses[index] = normalize_response(entry, None, str(exc))
                continue
            if not isinstance(result, dict):
                responses[index] = normalize_response(entries[index], None, "Method returned no result.")
            else:
                responses[index] = normalize_response(entries[index], result)
    return responses


def output_fieldnames(rows):
    preferred = [
        "qid",
        "status",
        "question_type",
        "difficulty_level",
        "primary_category",
        "question",
        "final_answer",
        "correct_answer",
        "reference_present",
        "is_correct",
        "judge_reasoning",
        "rule_is_correct",
        "rule_judge_reasoning",
        "llm_is_correct",
        "llm_judge_reasoning",
        "full_output",
        "correct_solution",
        "unit",
        "number_of_answers",
        "domain",
        "new_token_nums",
        "finish_reason",
        "was_truncated",
        "image",
        "image_count",
        "has_image",
        "error",
    ]
    all_keys = set()
    for row in rows:
        all_keys.update(row.keys())
    return [key for key in preferred if key in all_keys] + sorted(all_keys - set(preferred))


def safe_model_filename(model_key):
    import re
    return re.sub(r"[^a-z0-9._-]+", "_", model_key.lower()).strip("._-") or "model"


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
            cwd=Path(__file__).resolve().parents[1],
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions():
    packages = ("openai", "datasets", "pandas", "Pillow", "sympy", "latex2sympy2-extended")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def main():
    args = parse_args()
    if args.num_workers < 1 or args.judge_workers < 1:
        raise SystemExit("num_workers and judge_workers must be positive")
    if args.sample_size is not None and args.sample_size < 1:
        raise SystemExit("sample_size must be positive")
    if args.consistency_samples < 1:
        raise SystemExit("consistency_samples must be positive")
    if args.endpoint_url is None and (args.served_model or args.api_key_env or args.multimodal):
        raise SystemExit("--served_model, --api_key_env and --multimodal require --endpoint_url")
    if args.model_file and not Path(args.model_file).is_file():
        raise SystemExit(f"Model file not found: {args.model_file}")

    try:
        model_config = (
            ModelConfig(args.served_model or args.model, args.endpoint_url, args.api_key_env, args.multimodal)
            if args.endpoint_url else get_model_config(args.model)
        )
        configure_openai_compatible_client(model_config)
        if args.llm_judge:
            get_api_key(get_model_config(FORMULA_JUDGE_MODEL))
    except (KeyError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    try:
        data = load_eval_data(args.dataset, args.split, args.dataset_revision)
    except Exception as exc:
        raise SystemExit(f"Error loading MatSciBench dataset: {exc}") from exc

    print(f"Loaded {len(data)} questions from MatSciBench.")
    filtered_data = filter_data(data, args.method, model_config.multimodal)
    eligible_count = len(filtered_data)
    try:
        filtered_data = select_samples(filtered_data, args.sample_size, args.seed)
    except ValueError as exc:
        raise SystemExit(f"Invalid evaluation data: {exc}") from exc
    if args.sample_size is not None:
        print(f"Sample size: {len(filtered_data)} questions.")
    if not filtered_data:
        raise SystemExit("No questions remain after filtering.")

    method = load_method(args.method)
    if args.method == "consistency":
        method = partial(method, n_samples=args.consistency_samples)
    temperature = args.temperature if args.temperature is not None else (0.6 if args.method == "consistency" else 0.0)
    print(
        "Evaluating "
        f"{model_config.model_name} via {model_config.endpoint_url} "
        f"with method={args.method}, workers={args.num_workers}."
    )

    responses = run_model_requests(
        filtered_data,
        method,
        model_config.model_name,
        args.max_tokens,
        temperature,
        model_config.multimodal,
        args.num_workers,
    )

    for response in responses:
        response["model"] = args.model

    from evaluation.auto_judge import judge_responses

    decisions = judge_responses(
        responses,
        max_workers=args.judge_workers,
        use_llm_formula=args.llm_judge,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    csv_output_path = os.path.join(
        args.output_dir,
        f"{safe_model_filename(args.model)}_{args.method}_{timestamp}.csv",
    )

    fieldnames = output_fieldnames(decisions)
    for decision in decisions:
        for key in fieldnames:
            decision.setdefault(key, None)

    with open(csv_output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(decisions)

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "code_sha256": code_sha256(Path(__file__).resolve().parents[1]),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "evaluator_packages": package_versions(),
        "dataset": args.dataset,
        "split": args.split,
        "dataset_revision": args.dataset_revision,
        "dataset_file_sha256": file_sha256(Path(args.dataset)) if Path(args.dataset).is_file() else None,
        "loaded_questions": len(data),
        "eligible_questions": eligible_count,
        "selected_records_sha256": selected_records_sha256(filtered_data),
        "model_key": args.model,
        "served_model": model_config.model_name,
        "model_file": args.model_file,
        "model_file_sha256": file_sha256(Path(args.model_file)) if args.model_file else None,
        "endpoint_url": model_config.endpoint_url,
        "method": args.method,
        "consistency_samples": args.consistency_samples if args.method == "consistency" else None,
        "temperature": temperature,
        "max_tokens": args.max_tokens,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "judge_workers": args.judge_workers,
        "llm_judge": args.llm_judge,
        "results_csv": Path(csv_output_path).name,
        "summary": summarize(decisions),
    }
    manifest_path = Path(csv_output_path).with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved responses and decisions to {csv_output_path}")
    print(f"Saved run manifest to {manifest_path}")
    print(f"Accuracy: {manifest['summary']['overall']['accuracy']:.3f} "
          f"({manifest['summary']['overall']['correct']}/{manifest['summary']['overall']['total']})")
    print(f"Length-truncated generations: {manifest['summary']['overall']['length_truncations']}")
    if manifest["summary"]["overall"]["missing_reference"] and manifest["summary"]["overall"]["gradable_total"]:
        print(f"Gradable accuracy: {manifest['summary']['overall']['gradable_accuracy']:.3f} "
              f"({manifest['summary']['overall']['gradable_total']} questions with references)")


if __name__ == "__main__":
    main()
