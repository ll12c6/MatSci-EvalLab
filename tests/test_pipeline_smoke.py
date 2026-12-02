"""Offline integration test for the CLI, local endpoint, judging, and artifacts."""

import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
HAS_DEPS = all(importlib.util.find_spec(name) for name in ("pandas", "openai", "PIL", "latex2sympy2_extended"))


class MockCompletionHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        user_text = next(message["content"] for message in request["messages"] if message["role"] == "user")
        if "Question A" in user_text:
            content = r"\boxed{1}"
        elif "Question C" in user_text:
            content = r"\boxed{x+1}"
        elif "Question D" in user_text:
            content = "I will now calculate the value"
        else:
            content = ""
        finish_reason = "length" if "Question D" in user_text else "stop"
        body = json.dumps({
            "id": "mock-1", "object": "chat.completion", "created": 0, "model": request["model"],
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3 if content else 0, "total_tokens": 7 if content else 4},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@unittest.skipUnless(HAS_DEPS, "evaluator dependencies are not installed")
class PipelineSmokeTests(unittest.TestCase):
    def test_local_endpoint_keeps_empty_response_in_results(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_path = root / "sample.parquet"
            pd.DataFrame([
                {"qid": "a", "type": "NUM", "question": "Question A", "answer": "1", "solution": "", "unit": "", "number_of_answers": "single", "image": [], "difficulty_level": "easy", "primary_category": "Materials: Metals"},
                {"qid": "b", "type": "NUM", "question": "Question B", "answer": "2", "solution": "", "unit": "", "number_of_answers": "single", "image": [], "difficulty_level": "hard", "primary_category": "Materials: Metals"},
                {"qid": "c", "type": "FORMULA", "question": "Question C", "answer": "x+1", "solution": "", "unit": "", "number_of_answers": "single", "image": [], "difficulty_level": "medium", "primary_category": "Materials: Metals"},
                {"qid": "d", "type": "NUM", "question": "Question D", "answer": "3", "solution": "", "unit": "", "number_of_answers": "single", "image": [], "difficulty_level": "medium", "primary_category": "Materials: Metals"},
            ]).to_parquet(data_path)
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockCompletionHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                command = [
                    sys.executable, "-m", "evaluation.eval", "--model", "mock",
                    "--served_model", "mock", "--endpoint_url", f"http://127.0.0.1:{server.server_port}/v1",
                    "--dataset", str(data_path), "--output_dir", str(root / "results"),
                    "--num_workers", "1", "--judge_workers", "1",
                ]
                run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            manifest_path = next((root / "results").glob("*.json"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with (root / "results" / manifest["results_csv"]).open(newline="", encoding="utf-8") as handle:
                rows = {row["qid"]: row for row in csv.DictReader(handle)}
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows["a"]["is_correct"], "True", run.stdout + run.stderr + repr(rows))
            self.assertEqual(rows["b"]["status"], "empty_response")
            self.assertEqual(rows["c"]["is_correct"], "True", run.stdout + run.stderr + repr(rows))
            self.assertEqual(rows["d"]["finish_reason"], "length")
            self.assertEqual(manifest["summary"]["overall"]["length_truncations"], 1)
            self.assertEqual(manifest["summary"]["overall"]["accuracy"], 0.5)
            self.assertEqual(len(manifest["dataset_file_sha256"]), 64)
            self.assertEqual(len(manifest["code_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
