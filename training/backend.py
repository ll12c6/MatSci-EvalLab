"""Exercise NF4 CUDA forward/backward before any model download."""
import argparse
import json

from .data import dump_json


def check_backend():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable; offline data checks and CPU smoke tests still work.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training profile requires BF16 support.")
    try:
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16,
                                  quant_type="nf4", compress_statistics=True).to("cuda")
        inputs = torch.ones((2, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        layer(inputs).float().square().mean().backward()
        torch.cuda.synchronize()
        if inputs.grad is None or not torch.isfinite(inputs.grad).all():
            raise RuntimeError("NF4 backward returned invalid gradients.")
    except Exception as exc:
        raise RuntimeError(
            f"NF4 CUDA backend failed (PyTorch {torch.__version__}, CUDA {torch.version.cuda}). "
            "Install a compatible bitsandbytes/PyTorch pair; see docs/TRAINING_GUIDE_ZH.md. "
            f"Original error: {exc}"
        ) from exc
    return {"status": "passed", "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda, "bitsandbytes": bnb.__version__,
            "check": "NF4 Linear4bit forward and input-gradient backward, BF16",
            "limitation": "Small kernel test does not establish 4B model memory fit."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = check_backend()
    if args.output:
        from pathlib import Path
        path = Path(args.output)
        if path.exists():
            parser.error("Use a new output file.")
        path.parent.mkdir(parents=True, exist_ok=True)
        dump_json(path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
