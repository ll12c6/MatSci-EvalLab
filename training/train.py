"""Single-GPU QLoRA SFT. --dry-run needs only Python's standard library."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import re

from .audit import audit_rows
from .data import dump_json, read_rows, sha256

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "qwen3_4b_qlora.json"


def preflight(data_dir, config):
    data_dir = Path(data_dir)
    train = read_rows(data_dir / "train.jsonl")
    validation = read_rows(data_dir / "validation.jsonl")
    report = json.loads((data_dir / "audit.json").read_text(encoding="utf-8"))
    profile = report.get("data_profile")
    if profile == "worked-solutions-v2":
        from .worked_data import audit_worked
        if report.get("worked_code_sha256") != sha256(Path(__file__).with_name("worked_data.py")):
            raise ValueError("Worked-solution generator/auditor changed; rebuild v2 data.")
        fresh = audit_worked(train, validation)
    elif profile is None:
        fresh = audit_rows(train, validation)
    else:
        raise ValueError(f"Unknown data profile: {profile}")
    if not fresh["passed"]:
        raise ValueError(f"Data validation failed: {fresh['errors']}")
    if not report["passed"] or report.get("benchmark_screening") != "completed":
        raise ValueError("Run training.audit with --benchmark-parquet before training.")
    for name, expected in report["files"].items():
        if name not in {"train.jsonl", "validation.jsonl"}:
            raise ValueError("Unexpected file in audit manifest.")
        if sha256(data_dir / name) != expected:
            raise ValueError(f"Data changed after audit: {name}")
    if set(report["files"]) != {"train.jsonl", "validation.jsonl"}:
        raise ValueError("Incomplete audit manifest.")
    if report.get("audit_code_sha256") != sha256(Path(__file__).with_name("audit.py")):
        raise ValueError("Auditor changed; regenerate audit.json.")
    if report.get("generator_code_sha256") != sha256(Path(__file__).with_name("data.py")):
        raise ValueError("Generator changed; regenerate audit.json.")
    for key in ("max_length", "batch_size", "gradient_accumulation_steps", "lora_r", "lora_alpha"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if not 0 < config["learning_rate"] < 1 or config["epochs"] <= 0:
        raise ValueError("Invalid learning rate or epochs.")
    if not 0 <= config["lora_dropout"] < 1:
        raise ValueError("Invalid dropout.")
    return train, validation, report


def check_lengths(rows, tokenizer, max_length):
    lengths = []
    for row in rows:
        messages = row["prompt"] + row["completion"]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if len(ids) > max_length:
            raise ValueError(f"{row['qid']}: {len(ids)} tokens > max_length={max_length}; refusing truncation.")
        lengths.append(len(ids))
    return {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)}


def check_loss_masks(trainer):
    """Inspect the actual TRL-prepared data and actual collator, before optimization."""
    counts = {"sequences": 0, "supervised_tokens": 0, "masked_tokens": 0}
    for dataset in (trainer.train_dataset, trainer.eval_dataset):
        for row in dataset:
            mask = row.get("completion_mask")
            if mask is None or len(mask) != len(row["input_ids"]) or not any(mask) or mask[0] != 0:
                raise ValueError("Missing/invalid completion mask; refusing to train on prompts.")
            features = {key: row[key] for key in ("input_ids", "attention_mask", "completion_mask") if key in row}
            batch = trainer.data_collator([features])
            labels = batch["labels"][0].tolist()
            for idx, supervised in enumerate(mask):
                expected = row["input_ids"][idx] if supervised else -100
                if labels[idx] != expected:
                    raise ValueError("Collator labels disagree with completion-only supervision.")
            if any(label != -100 for label in labels[len(mask):]):
                raise ValueError("Padding tokens must not contribute to loss.")
            counts["sequences"] += 1
            counts["supervised_tokens"] += sum(bool(x) for x in mask)
            counts["masked_tokens"] += sum(not x for x in mask)
    return counts


def load_base(model_id, revision):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this QLoRA entry point; use --dry-run for CPU validation.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires BF16-capable CUDA hardware.")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant, dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()}, trust_remote_code=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--output", type=Path, default=Path("results/training/qwen3_4b_v1"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Use e.g. 2 for a GPU smoke run; otherwise use configured epochs.")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train, validation, audit = preflight(args.data_dir, config)
    if args.dry_run:
        print(json.dumps({"status": "offline_preflight_passed", "train": len(train), "validation": len(validation),
                          "model": config["model_id"], "data_sha256": audit["files"],
                          "not_checked": ["tokenization", "loss masks", "CUDA memory", "training", "adapter reload"]},
                         ensure_ascii=False, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be empty; use a new run directory to preserve evidence.")
    try:
        import torch
        from datasets import Dataset
        from huggingface_hub import model_info
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoTokenizer, set_seed
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit("Training dependencies missing. See docs/TRAINING_GUIDE_ZH.md; " + str(exc)) from exc
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU available. Offline preflight succeeded; real training requires CUDA.")
    from .backend import check_backend
    backend_report = check_backend()
    # Resolve a branch/tag once; all weight/tokenizer loads use the immutable commit.
    revision = config.get("model_revision", "main")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        revision = model_info(config["model_id"], revision=revision).sha
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Could not resolve an immutable model revision.")
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=revision, trust_remote_code=False)
    if not tokenizer.chat_template or not tokenizer.eos_token:
        raise ValueError("The tokenizer must provide a chat template and EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    lengths = check_lengths(train + validation, tokenizer, config["max_length"])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "started", "backend": backend_report, "config": config, "resolved_model_revision": revision,
        "data_profile": audit.get("data_profile", "synthetic-materials-v1"),
        "max_steps_override": args.max_steps, "data_sha256": audit["files"],
        "benchmark_sha256": audit["benchmark_sha256"], "lengths": lengths,
        "python": platform.python_version(), "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "packages": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets")},
        "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        "audit_report_sha256": sha256(args.data_dir / "audit.json"),
    }
    dump_json(args.output / "run.json", manifest)
    try:
        model = prepare_model_for_kbit_training(load_base(config["model_id"], revision),
                                                use_gradient_checkpointing=True)
        model.config.use_cache = False
        lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                          lora_dropout=config["lora_dropout"], target_modules="all-linear",
                          bias="none", task_type="CAUSAL_LM")
        def dataset(rows):
            return Dataset.from_list([{k: row[k] for k in ("prompt", "completion")} for row in rows])
        training_args = SFTConfig(
            output_dir=str(args.output), max_length=config["max_length"],
            per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], num_train_epochs=config["epochs"],
            max_steps=args.max_steps if args.max_steps is not None else -1,
            bf16=True, fp16=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            completion_only_loss=True, assistant_only_loss=False, packing=False,
            eos_token=tokenizer.eos_token, eval_strategy="epoch", save_strategy="epoch",
            save_total_limit=2, logging_steps=1, report_to="none",
            seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
            optim="adamw_torch", warmup_ratio=0.03,
        )
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset(train),
                             eval_dataset=dataset(validation), processing_class=tokenizer, peft_config=lora)
        manifest["loss_mask_check"] = check_loss_masks(trainer)
        dump_json(args.output / "run.json", manifest)
        result = trainer.train()
        eval_result = trainer.evaluate()
        adapter_dir = args.output / "adapter"
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(adapter_dir)
        manifest.update(status="trained", training_metrics=result.metrics, validation_metrics=eval_result,
                        peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(),
                        adapter_files={p.name: sha256(p) for p in adapter_dir.iterdir() if p.is_file()},
                        next_step="Run training.infer to verify adapter reload; training loss is not benchmark accuracy.")
        dump_json(args.output / "run.json", manifest)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        dump_json(args.output / "run.json", manifest)
        raise


if __name__ == "__main__":
    main()
