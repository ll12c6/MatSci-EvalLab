"""Read-only model download monitor for a separate VS Code task terminal."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("HF_HOME", str(ROOT / "models" / "hf-cache")))
COUNTER = re.compile(r"observed bytes sent so far = (\d+); completed transmissions = (\d+)")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report():
    now = datetime.now().astimezone()
    pointer = ROOT / "results" / "vscode" / "latest_trial.json"
    if not pointer.exists():
        raise RuntimeError("No task 04 attempt found. Start the trial task first.")
    attempt = read_json(pointer)
    run = (ROOT / attempt["run"]).resolve()
    if not run.is_relative_to((ROOT / "results" / "training").resolve()):
        raise ValueError("Invalid trial path.")
    manifest_path = run / "run.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    model_id = manifest.get("config", {}).get("model_id", "Qwen/Qwen3-4B-Instruct-2507")
    repo = CACHE / "hub" / ("models--" + model_id.replace("/", "--"))
    revision = manifest.get("resolved_model_revision")
    snapshot = repo / "snapshots" / revision if revision else None
    index_path = snapshot / "model.safetensors.index.json" if snapshot else None
    names = sorted(set(read_json(index_path)["weight_map"].values())) if index_path and index_path.exists() else []
    if any(Path(n).name != n for n in names):
        raise ValueError("Invalid shard filename.")
    completed = [n for n in names if (snapshot / n).is_file()]
    print(f"\n[{now.strftime('%H:%M:%S')}] Trial: {attempt.get('status')} / model run: {manifest.get('status', 'preparing')}")
    print(f"Completed shard files: {len(completed)}/{len(names) if names else '?'}")
    for name in names:
        path = snapshot / name
        print(f"  {name}: {path.stat().st_size / 1e9:.3f} GB" if path.is_file() else f"  {name}: not completed")
    paths = list((CACHE / "xet" / "logs").glob("*.log"))
    points = []
    if paths:
        log = max(paths, key=lambda p: p.stat().st_mtime)
        # Limit reads and display counters only; URLs and auth fields are never printed.
        with log.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - 524288)
            stream.seek(start)
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        for line in lines[1:] if start else lines:
            try:
                row = json.loads(line)
                match = COUNTER.search(str(row.get("fields", {}).get("message", "")))
                if match:
                    timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
                    points.append((timestamp, int(match[1]), int(match[2])))
            except (ValueError, KeyError, TypeError):
                continue
    if points:
        stamp, count, transfers = points[-1]
        age = max(0, (now - stamp).total_seconds())
        print(f"Xet latest-log counter: {count / 1e9:.3f} GB; completed transmissions: {transfers}; record age: {age:.0f}s")
        print(f"Counter timestamp: {stamp.astimezone().strftime('%H:%M:%S')}")
        if len(points) >= 2:
            earlier = points[max(0, len(points) - 7)]
            delta = count - earlier[1]
            seconds = (stamp - earlier[0]).total_seconds()
            if seconds > 0 and delta >= 0:
                print(f"Counter increase in {seconds:.0f}s: {delta / 1e6:.1f} MB ({delta / seconds / 1e6:.2f} MB/s)")
        print("Xet counters may include overhead/retries; they are not a percentage of final model bytes.")
        print("Counters come from the most recently updated Xet log; do not run other downloads concurrently.")
    else:
        print("No recent Xet counter available. This alone does not establish a stalled download.")
    if names and len(completed) == len(names):
        print("All shard filenames are present. Check task 04 for model loading/training or errors.")
    print("Read-only monitor. Stopping this task does not stop training.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        while True:
            try:
                report()
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Monitor: {exc}", flush=True)
                if args.once:
                    raise SystemExit(1)
            if args.once:
                return
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nMonitor stopped. Task 04 is unaffected.")


if __name__ == "__main__":
    main()
