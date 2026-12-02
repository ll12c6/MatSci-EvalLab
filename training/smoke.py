"""Offline tiny random-model integration test; not a materials-science model."""
import argparse
import copy
import importlib.metadata
from pathlib import Path
import tempfile

from .data import dump_json, generate
from .train import check_lengths, check_loss_masks, load_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/training_smoke.json"))
    parser.add_argument("--cuda-4bit", action="store_true", help="Also exercise NF4 QLoRA on the local CUDA GPU.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file.")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, set_seed
    from trl import SFTConfig, SFTTrainer
    set_seed(42)
    torch.set_num_threads(2)
    rows = generate()
    train_rows = [r for r in rows if r["split"] == "train"][:4]
    val_rows = [r for r in rows if r["split"] == "validation"][:2]
    raw = Tokenizer(models.WordLevel(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.train_from_iterator(
        [m["content"] for r in train_rows for m in r["prompt"] + r["completion"]],
        trainers.WordLevelTrainer(special_tokens=["<pad>", "<unk>", "<eos>", "<system>", "<user>", "<assistant>"]),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ '<' + message['role'] + '> ' + message['content'] + ' <eos> ' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    )
    lengths = check_lengths(rows, tokenizer, 512)
    config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                        head_dim=16, max_position_embeddings=512,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    base = Qwen3ForCausalLM(config)
    original_state = copy.deepcopy(base.state_dict())
    def dataset(records):
        return Dataset.from_list([{k: r[k] for k in ("prompt", "completion")} for r in records])
    with tempfile.TemporaryDirectory() as tmp:
        backend = None
        base_dir = Path(tmp) / "base"
        if args.cuda_4bit:
            from .backend import check_backend
            backend = check_backend()
            base.save_pretrained(base_dir)
            base = prepare_model_for_kbit_training(load_base(str(base_dir), None))
        trainer = SFTTrainer(
            model=base, processing_class=tokenizer,
            train_dataset=dataset(train_rows), eval_dataset=dataset(val_rows),
            peft_config=LoraConfig(r=4, lora_alpha=8, lora_dropout=0, target_modules="all-linear",
                                   task_type="CAUSAL_LM", bias="none"),
            args=SFTConfig(output_dir=tmp, use_cpu=not args.cuda_4bit, bf16=args.cuda_4bit, fp16=False,
                           max_length=512, max_steps=2, per_device_train_batch_size=1,
                           per_device_eval_batch_size=1, gradient_accumulation_steps=1,
                           completion_only_loss=True, packing=False, report_to="none",
                           save_strategy="no", logging_steps=1, learning_rate=1e-3,
                           dataloader_pin_memory=False, seed=42),
        )
        masks = check_loss_masks(trainer)
        result = trainer.train()
        if not torch.isfinite(torch.tensor(result.training_loss)):
            raise AssertionError("Non-finite training loss.")
        if not any(torch.count_nonzero(p).item() for name, p in trainer.model.named_parameters() if "lora_B" in name):
            raise AssertionError("Adapter weights were not updated.")
        saved = Path(tmp) / "adapter"
        trainer.model.save_pretrained(saved)
        tokenizer.save_pretrained(saved)
        trainer.model.eval()
        probe = tokenizer("calculate density", return_tensors="pt").to(trainer.model.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.cuda_4bit):
            before = trainer.model(**probe).logits
        if args.cuda_4bit:
            reloaded_base = prepare_model_for_kbit_training(load_base(str(base_dir), None))
        else:
            reloaded_base = Qwen3ForCausalLM(config)
            reloaded_base.load_state_dict(original_state)
        reloaded = PeftModel.from_pretrained(reloaded_base, saved)
        reloaded.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.cuda_4bit):
            after = reloaded(**probe).logits
        max_error = (before - after).abs().max().item()
        if not torch.allclose(before.float(), after.float(), atol=1e-6, rtol=1e-5):
            raise AssertionError(f"Adapter reload changed logits: {max_error}")
        report = {
            "status": "passed", "model": "random tiny Qwen3; 1 layer, hidden size 32",
            "device": "cuda_nf4" if args.cuda_4bit else "cpu", "backend": backend, "steps": 2, "training_loss": result.training_loss,
            "loss_masks": masks, "lengths_all_200": lengths, "reload_max_logit_error": max_error,
            "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "trl", "peft")},
            "not_verified": ([] if args.cuda_4bit else ["4-bit CUDA kernels"]) +
                            ["4B model memory fit", "official Qwen tokenizer", "domain accuracy"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(args.output, report)
    print(f"Tiny training / loss-mask / adapter reload test passed; logit error={max_error}")


if __name__ == "__main__":
    main()

