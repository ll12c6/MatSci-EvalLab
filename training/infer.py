"""Reload a saved adapter (or its base model) with the recorded revision and precision."""
import argparse
import json
from pathlib import Path

from .data import SYSTEM, dump_json, sha256
from .train import load_base
from .generation import PROTOCOL, greedy_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--base-only", action="store_true", help="Same model revision and NF4 precision, without adapter.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.output.exists():
        parser.error("Use positive --max-new-tokens and a new output file.")
    manifest = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if manifest["status"] != "trained":
        raise ValueError("Training run did not finish successfully.")
    for name, expected in manifest["adapter_files"].items():
        if Path(name).name != name or sha256(args.run / "adapter" / name) != expected:
            raise ValueError(f"Adapter artifact changed: {name}")
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from .backend import check_backend
    check_backend()
    revision = manifest["resolved_model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(args.run / "adapter", local_files_only=True)
    model = load_base(manifest["config"]["model_id"], revision)
    if not args.base_only:
        model = PeftModel.from_pretrained(model, args.run / "adapter", is_trainable=False)
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    generation_args, effective = greedy_arguments(model, tokenizer, args.max_new_tokens)
    with torch.inference_mode():
        output = model.generate(**inputs, **generation_args)
    generated = output[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(args.output, {
        "mode": "base" if args.base_only else "adapter", "model_revision": revision,
        "generation_protocol": PROTOCOL, "effective_generation_config": effective,
        "run_manifest_sha256": sha256(args.run / "run.json"), "prompt": args.prompt, "output": text,
        "generated_tokens": len(generated),
        "finish_reason": "stop" if len(generated) and generated[-1].item() == tokenizer.eos_token_id else "length",
        "note": "Reload/generation smoke evidence; this is not a scored benchmark run.",
    })
    print(text)


if __name__ == "__main__":
    main()
