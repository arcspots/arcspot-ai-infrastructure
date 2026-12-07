"""Native prefill regression tests with local HTTP fixtures."""

import argparse
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import profile_prefill as prefill


class MeasurementTests(unittest.TestCase):
    def response(self):
        return {"timings": {
            "prompt_n": 1, "cache_n": 27, "prompt_ms": 13,
            "predicted_n": 8, "predicted_ms": 87,
        }}

    def test_actual_counts_are_preserved(self):
        row = prefill.measurement(self.response(), "on", 8, 102)
        self.assertEqual(row["total_input_tokens"], 28)
        self.assertEqual(row["processed_tokens"], 1)
        self.assertEqual(row["cached_tokens"], 27)

    def test_disabled_cache_must_have_zero_reuse(self):
        with self.assertRaisesRegex(ValueError, "cache_prompt=false"):
            prefill.measurement(self.response(), "off", 8, 102)

    def test_missing_and_nonfinite_timings_fail(self):
        for value in (None, float("nan"), float("inf"), -1, True):
            with self.subTest(value=value):
                response = self.response()
                response["timings"]["prompt_ms"] = value
                with self.assertRaises(ValueError):
                    prefill.measurement(response, "on", 8, 102)

    def test_fractional_token_counts_fail(self):
        response = self.response()
        response["timings"]["prompt_n"] = 1.5
        with self.assertRaisesRegex(ValueError, "integer"):
            prefill.measurement(response, "on", 8, 102)

    def test_truncated_input_fails(self):
        response = self.response()
        response["truncated"] = True
        with self.assertRaisesRegex(ValueError, "truncated"):
            prefill.measurement(response, "on", 8, 102)

    def test_generation_ending_before_budget_is_accepted(self):
        response = self.response()
        response["timings"]["predicted_n"] = 3
        self.assertEqual(prefill.measurement(response, "on", 8, 102)["generated_tokens"], 3)

    def test_generation_above_budget_fails(self):
        response = self.response()
        response["timings"]["predicted_n"] = 9
        with self.assertRaisesRegex(ValueError, "exceeded"):
            prefill.measurement(response, "on", 8, 102)

    def test_warmup_is_excluded_from_median(self):
        rows = []
        for phase, value in (("warmup", 999), ("measured", 11), ("measured", 13)):
            row = prefill.measurement(self.response(), "on", 8, 100)
            row["prefill_ms"] = value
            row["phase"] = phase
            rows.append(row)
        summary = prefill.summarize_samples(rows)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["prefill_ms"]["median"], 12)

    def test_client_elapsed_excludes_response_file_write(self):
        events = []
        ticks = iter((1.0, 1.1))

        def clock():
            events.append("clock")
            return next(ticks)

        destination = Mock()
        destination.write_bytes.side_effect = lambda raw: events.append("write")
        with patch.object(prefill, "urlopen", return_value=io.BytesIO(b'{"ok": true}')):
            with patch.object(prefill.time, "perf_counter", side_effect=clock):
                response, elapsed = prefill.post_json(
                    "http://127.0.0.1/completion", {}, 5, destination,
                )
        self.assertEqual(response, {"ok": True})
        self.assertAlmostEqual(elapsed, 100)
        self.assertEqual(events, ["clock", "clock", "write"])

    def test_interruption_preserves_completed_measurements(self):
        telemetry = Mock()
        telemetry.fetch.return_value = {}
        telemetry.errors = set()
        args = argparse.Namespace(
            max_tokens=8, slot=0, seed=42, warmup=0, requests=2,
            native_url="http://127.0.0.1", timeout=5,
        )
        case = {
            "case_number": 1, "repeat": 1, "words": 16, "cache_mode": "on",
            "prompt": "fixture", "tokenizer_text_tokens": 28,
            "directory": "case-001", "status": "running",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            responses = [(self.response(), 100), KeyboardInterrupt()]
            with patch.object(prefill, "post_json", side_effect=responses):
                with self.assertRaises(KeyboardInterrupt):
                    prefill.run_case(args, telemetry, root, case)
            saved = json.loads((root / "case-001" / "case.json").read_text())
            self.assertEqual(saved["status"], "interrupted")
            self.assertEqual(saved["summary"]["count"], 1)
            self.assertTrue((root / "case-001" / "samples.csv").is_file())

    def test_input_options_are_validated(self):
        for values in (("--requests", "0"), ("--timeout", "nan"), ("--slot", "-1")):
            with self.subTest(values=values), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    prefill.parse_args(list(values))


class NativeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), NativeHandler)
        self.previous = {}
        self.payloads = []
        self.fail_at = None
        self.false_cache_bug = False
        self.metrics = {name: 0 for name in prefill.NATIVE_COUNTERS}


class NativeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, status=200, content_type="application/json"):
        body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send({"status": "ok"})
        elif self.path == "/props":
            self.send({"total_slots": 4, "default_generation_settings": {"n_ctx": 2048}})
        elif self.path == "/metrics":
            self.send("\n".join(f"{key} {value}" for key, value in self.server.metrics.items()), content_type="text/plain")
        else:
            self.send({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.send({"tokens": list(range(len(payload["content"].split())))})
            return
        if self.path != "/completion":
            self.send({"error": "unknown endpoint"}, 404)
            return
        self.server.payloads.append(payload)
        if len(self.server.payloads) == self.server.fail_at:
            self.send({"error": "fixture failure"}, 500)
            return
        prompt = payload["prompt"]
        slot = payload["id_slot"]
        total = len(prompt.split())
        cached = total - 1 if payload["cache_prompt"] and self.server.previous.get(slot) == prompt else 0
        if self.server.false_cache_bug and not payload["cache_prompt"]:
            cached = 1
        processed = total - cached
        self.server.previous[slot] = prompt
        self.server.metrics["llamacpp:prompt_tokens_total"] += processed
        self.server.metrics["llamacpp:prompt_tokens_cached_total"] += cached
        self.server.metrics["llamacpp:prompt_seconds_total"] += processed * 0.001
        self.server.metrics["llamacpp:tokens_predicted_total"] += 8
        self.server.metrics["llamacpp:tokens_predicted_seconds_total"] += 0.08
        self.send({"timings": {
            "prompt_n": processed, "cache_n": cached, "prompt_ms": processed,
            "predicted_n": 8, "predicted_ms": 80,
        }})


class NativeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.server = NativeServer()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.temporary = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temporary.cleanup()

    def run_experiment(self, *extra):
        environment = {
            key: value for key, value in os.environ.items()
            if not key.lower().endswith("_proxy")
        }
        command = [
            sys.executable, str(ROOT / "scripts" / "profile_prefill.py"),
            "--native-url", f"http://127.0.0.1:{self.server.server_port}",
            "--word-counts", "16", "--requests", "2", "--warmup", "1",
            "--repeats", "1", "--output-dir", self.temporary.name, *extra,
        ]
        result = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=20)
        manifest_path = next(Path(self.temporary.name).glob("prefill-*/experiment.json"))
        manifest = json.loads(manifest_path.read_text())
        return result, manifest, manifest_path.parent

    def test_cold_and_reused_cache_cases_complete(self):
        result, manifest, root = self.run_experiment()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(len(self.server.payloads), 6)
        cold, cached = manifest["cases"]
        self.assertEqual(cold["summary"]["count"], 2)
        self.assertEqual(cold["summary"]["cached_tokens"]["median"], 0)
        self.assertEqual(cached["summary"]["processed_tokens"]["median"], 1)
        self.assertGreater(cached["summary"]["cached_tokens"]["median"], 0)
        self.assertEqual(cold["telemetry_issues"], [])
        self.assertTrue(all(payload["id_slot"] == 0 for payload in self.server.payloads))
        with (root / cold["directory"] / "samples.csv").open() as sample_file:
            samples = list(csv.DictReader(sample_file))
        self.assertEqual([row["phase"] for row in samples], ["warmup", "measured", "measured"])
        self.assertIn("Paired comparisons", (root / "comparison.md").read_text())

    def test_failure_preserves_raw_response_and_partial_samples(self):
        self.server.fail_at = 3
        result, manifest, root = self.run_experiment()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(len(manifest["cases"]), 1)
        case = manifest["cases"][0]
        self.assertEqual(case["status"], "failed")
        self.assertEqual(case["summary"]["count"], 1)
        directory = root / case["directory"]
        self.assertTrue((directory / "response-003-measured.json").is_file())
        self.assertTrue((directory / "after.json").is_file())
        self.assertEqual(json.loads((directory / "case.json").read_text())["status"], "failed")

    def test_cache_reuse_in_disabled_case_is_rejected(self):
        self.server.false_cache_bug = True
        result, manifest, _ = self.run_experiment()
        self.assertEqual(result.returncode, 1)
        self.assertIn("cache_prompt=false", manifest["error"])
        self.assertEqual(manifest["cases"][0]["summary"]["count"], 0)

    def test_invalid_slot_stops_before_completion(self):
        result, manifest, _ = self.run_experiment("--slot", "4")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.server.payloads, [])
        self.assertIn("total_slots", manifest["error"])

    def test_oversized_input_stops_before_completion(self):
        result, manifest, _ = self.run_experiment("--word-counts", "2048")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.server.payloads, [])
        self.assertIn("context", manifest["error"])

    def test_repeat_order_alternates_cache_modes(self):
        result, manifest, _ = self.run_experiment("--repeats", "2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([case["cache_mode"] for case in manifest["cases"]], ["off", "on", "on", "off"])


if __name__ == "__main__":
    unittest.main()
