"""VS Code task entry points. Commands and model runs stay in the task terminal."""
import argparse
from datetime import datetime
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / ".venv" / "Scripts" / "python.exe"
TRAIN = ROOT / ".venv-train" / "Scripts" / "python.exe"
RESULTS = ROOT / "results" / "vscode"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def module(python, name, *args):
    return [str(python), "-B", "-m", name, *map(str, args)]


def commands(action, output):
    if action == "check":
        return [module(EVAL, "training.train", "--dry-run"), module(TRAIN, "training.backend")]
    if action == "tiny":
        return [module(TRAIN, "training.smoke", "--cuda-4bit", "--output", output / "tiny_report.json")]
    if action in ("trial", "full"):
        cmd = module(TRAIN, "training.train", "--output", output)
        return [cmd + ["--max-steps", "2"] if action == "trial" else cmd]
    if action == "review":
        return []
    if action == "train_worked":
        experiment = worked_experiment()
        return [module(EVAL, "training.train", "--config", experiment["model_config"],
                       "--data-dir", experiment["data_dir"], "--dry-run"),
                module(TRAIN, "training.train", "--config", experiment["model_config"],
                       "--data-dir", experiment["data_dir"], "--output", output)]
    if action in ("evaluate_transfer", "evaluate_transfer_budget", "evaluate_confirmation"):
        name = {"evaluate_transfer": "matsci_transfer_v1.json",
                "evaluate_transfer_budget": "matsci_transfer_budget_v1.json",
                "evaluate_confirmation": "matsci_confirmation_v1.json"}[action]
        path = ROOT / "training/configs" / name
        protocol = json.loads(path.read_text(encoding="utf-8"))
        run = (ROOT / protocol["training_run"]).resolve()
        if not run.is_relative_to((ROOT / "results/training").resolve()):
            raise ValueError("Frozen V2 training run must be inside results/training.")
        if hashlib.sha256((run / "run.json").read_bytes()).hexdigest() != protocol["training_run_manifest_sha256"]:
            raise ValueError("Frozen V2 training manifest changed.")
        arguments = ["--run", run, "--data-dir", protocol["data_dir"], "--benchmark-cohort", path,
                     "--max-new-tokens", protocol["max_new_tokens"], "--output", output / "comparison"]
        if action == "evaluate_transfer_budget":
            arguments += ["--budget-source", ROOT / protocol["budget_diagnostic"]["source_report"]]
        if action in ("evaluate_transfer_budget", "evaluate_confirmation"):
            return [module(EVAL, "training.validation_eval", *arguments, "--dry-run"),
                    module(TRAIN, "training.validation_eval", *arguments)]
        return [module(TRAIN, "training.validation_eval", *arguments)]
    # Use only the latest attempt of the same kind, not an older successful run.
    kind = "train_worked" if action == "evaluate_worked" else ("trial" if action == "load" else "full")
    pointer = RESULTS / f"latest_{kind}.json"
    if not pointer.exists():
        if action == "evaluate_worked":
            raise ValueError(
                "尚未找到 V2 训练记录。请在 VS Code 按 Ctrl+P，输入 task MatSci，"
                "先运行‘MatSci: 12 V2 解答监督微调（一轮）’。\n"
                "等待 TASK SUCCEEDED: train_worked 后，再运行任务 13。"
            )
        raise ValueError(f"No {kind} training record found; run the corresponding training task first.")
    attempt = json.loads(pointer.read_text(encoding="utf-8"))
    if attempt["status"] != "succeeded":
        raise ValueError(f"The latest {kind} training did not succeed. Inspect its log before loading.")
    run = (ROOT / attempt["run"]).resolve()
    if not run.is_relative_to((ROOT / "results" / "training").resolve()):
        raise ValueError("Trial path must be inside results/training.")
    if json.loads((run / "run.json").read_text(encoding="utf-8"))["status"] != "trained":
        raise ValueError("The selected training run is not complete.")
    if action == "evaluate_worked":
        experiment = worked_experiment()
        trained = json.loads((run / "run.json").read_text(encoding="utf-8"))
        expected_config = json.loads((ROOT / experiment["model_config"]).read_text(encoding="utf-8"))
        if trained["config"] != expected_config or trained.get("data_profile") != "worked-solutions-v2":
            raise ValueError("Latest v2 run does not match the pinned worked-solution experiment.")
        return [module(TRAIN, "training.validation_eval", "--run", run, "--data-dir", experiment["data_dir"],
                       "--output", output / "comparison", "--max-new-tokens", "512"),
                module(EVAL, "training.compare_adapters", "--baseline", ROOT / experiment["baseline_comparison"],
                       "--candidate", output / "comparison" / "comparison.json", "--output", output / "v1_vs_v2.json")]
    if action == "evaluate_budget":
        previous = read_previous_evaluation()
        return [module(TRAIN, "training.validation_eval", "--run", run, "--output", output / "comparison",
                       "--per-family", "3", "--max-new-tokens", "1024", "--budget-source", previous)]
    if action == "evaluate_fixed":
        return [module(TRAIN, "training.validation_eval", "--run", run, "--output", output / "comparison",
                       "--per-family", "3", "--max-new-tokens", "512")]
    if action == "evaluate":
        return [module(TRAIN, "training.validation_eval", "--run", run, "--output", output / "comparison")]
    return [module(TRAIN, "training.infer", "--run", run, "--prompt", "Convert 2 MPa to Pa.",
                   "--output", output / "adapter_probe.json")]


def worked_experiment():
    experiment = json.loads((ROOT / "training/configs/worked_v2_experiment.json").read_text(encoding="utf-8"))
    for field, digest_field in (("baseline_comparison", "baseline_comparison_sha256"),
                                ("baseline_training_run", "baseline_run_manifest_sha256")):
        path = (ROOT / experiment[field]).resolve()
        if not path.is_relative_to((ROOT / "results").resolve()):
            raise ValueError("Pinned baseline must be inside results.")
        if field == "baseline_training_run":
            path = path / "run.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != experiment[digest_field]:
            raise ValueError("Pinned baseline changed; preserve the v1 evidence.")
    config = json.loads((ROOT / experiment["model_config"]).read_text(encoding="utf-8"))
    expected = dict(experiment["baseline_training_config"])
    expected["model_revision"] = experiment["resolved_model_revision"]
    if config != expected:
        raise ValueError("V2 is a completion-only ablation; other training hyperparameters must match v1.")
    return experiment


def read_previous_evaluation():
    state = json.loads((RESULTS / "latest_evaluate.json").read_text(encoding="utf-8"))
    if state["status"] != "succeeded":
        raise ValueError("Run task 09 successfully before the budget diagnostic.")
    folder = (ROOT / state["run"]).resolve()
    if not folder.is_relative_to(RESULTS.resolve()):
        raise ValueError("Previous evaluation must be inside results/vscode.")
    return folder / "comparison" / "comparison.json"


def review():
    from collections import Counter
    counts = Counter()
    for split in ("train", "validation"):
        path = ROOT / "data" / "synthetic_v1" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            family = row["family"]
            if counts[family] >= 2:
                continue
            counts[family] += 1
            print(f"\n[{split}] {row['qid']}\nQuestion: {row['prompt'][-1]['content']}\n"
                  f"Solution: {row['completion'][0]['content']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "review", "tiny", "trial", "load", "full", "load_full", "evaluate", "evaluate_budget", "evaluate_fixed", "train_worked", "evaluate_worked", "evaluate_transfer", "evaluate_transfer_budget", "evaluate_confirmation"])
    parser.add_argument("--preview", action="store_true", help="Print command plan without executing or writing.")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = RESULTS / f"{args.action}_{stamp}"
    output = (ROOT / "results" / "training" / f"qwen3_4b_{args.action}_{stamp}"
              if args.action in ("trial", "full", "train_worked") else log_dir)
    try:
        cmds = commands(args.action, output)
    except (ValueError, OSError) as exc:
        print(f"TASK NOT STARTED: {args.action}\n{exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
    if args.preview:
        print(json.dumps({"action": args.action, "cwd": str(ROOT), "commands": cmds,
                          "output": str(output)}, ensure_ascii=False, indent=2))
        return
    for cmd in cmds:
        if not Path(cmd[0]).is_file():
            raise FileNotFoundError(f"Python interpreter not found: {cmd[0]}")
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / "models" / "hf-cache"))
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    log_dir.mkdir(parents=True, exist_ok=False)
    status = {"action": args.action, "status": "running", "run": str(output.relative_to(ROOT)),
              "log": str((log_dir / "terminal.log").relative_to(ROOT)),
              "terminal_program": os.environ.get("TERM_PROGRAM", "unknown"), "commands": cmds}
    status_path = log_dir / "status.json"
    pointer = RESULTS / f"latest_{args.action}.json"
    write_json(status_path, status)
    write_json(pointer, status)
    print(f"Project: {ROOT}\nTask: {args.action}\nOutput: {output}\nLog: {log_dir / 'terminal.log'}", flush=True)
    try:
        if args.action == "review":
            review()
        with (log_dir / "terminal.log").open("w", encoding="utf-8") as log:
            for cmd in cmds:
                print("\n> " + subprocess.list2cmdline(cmd), flush=True)
                with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                      errors="replace") as child:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = child.wait()
                if code:
                    raise RuntimeError(f"Command failed with exit code {code}; see {log_dir / 'terminal.log'}")
        if args.action in ("trial", "full", "train_worked"):
            manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
            if manifest["status"] != "trained":
                raise RuntimeError("Training exited without a completed run manifest.")
        status["status"] = "succeeded"
    except (Exception, KeyboardInterrupt) as exc:
        status.update(status="failed", error=str(exc) or "Interrupted")
        raise
    finally:
        write_json(status_path, status)
        write_json(pointer, status)
    print(f"\nTASK SUCCEEDED: {args.action}\nResults: {output}", flush=True)


if __name__ == "__main__":
    main()
