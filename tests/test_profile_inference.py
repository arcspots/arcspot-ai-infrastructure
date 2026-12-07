"""Regression checks for the experiment runner and the existing benchmark CLI."""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "profile_inference.py"
SPEC = importlib.util.spec_from_file_location("profile_inference", RUNNER)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


class ProfileTests(unittest.TestCase):
    def test_metrics_labels_and_nonfinite_values(self):
        metrics = profile.parse_metrics('''
# HELP arcspot_worker_max_concurrency Worker capacity
arcspot_worker_max_concurrency{provider="llama_cpp",worker="local\\\"{}"} 4
arcspot_inference_queue_wait_seconds_sum 0.0
arcspot_system_cpu_usage_percent 2.5e1 1700000000
arcspot_process_cpu_usage_percent NaN
unknown_metric 100
''')
        self.assertEqual(metrics['arcspot_worker_max_concurrency{provider="llama_cpp",worker="local\\\"{}"}'], 4)
        self.assertEqual(metrics["arcspot_inference_queue_wait_seconds_sum"], 0)
        self.assertEqual(metrics["arcspot_system_cpu_usage_percent"], 25)
        self.assertNotIn("arcspot_process_cpu_usage_percent", metrics)
        self.assertNotIn("unknown_metric", metrics)

    def test_counter_missing_reset_and_real_zero(self):
        changes, issues = profile.counter_changes(
            {"zero": 3, "reset": 9}, {"zero": 3, "reset": 2},
            ("zero", "reset", "missing"),
        )
        self.assertEqual(changes, {"zero": 0, "reset": None, "missing": None})
        self.assertEqual(len(issues), 2)

    def test_failed_requests_override_zero_exit_status(self):
        report = {"summary": {"requests_total": 20, "requests_successful": 4, "requests_failed": 16}}
        self.assertFalse(profile.validate_report(report, argparse.Namespace(requests=20)))

    def test_snapshot_scopes_and_observation_count(self):
        gateway_before = {name: 0 for name in profile.GATEWAY_COUNTERS}
        gateway_after = dict(gateway_before)
        gateway_after["arcspot_inference_queue_wait_seconds_count"] = 22
        gateway_after["arcspot_inference_queue_wait_seconds_sum"] = 11
        native_before = {name: 0 for name in profile.NATIVE_COUNTERS}
        native_after = dict(native_before)
        native_after["llamacpp:prompt_tokens_total"] = 30
        native_after["llamacpp:prompt_tokens_cached_total"] = 70
        result = profile.analyze_snapshots(
            {"gateway": gateway_before, "native": native_before},
            {"gateway": gateway_after, "native": native_after}, 22,
        )
        self.assertEqual(result["queue_wait_mean_seconds"], 0.5)
        self.assertEqual(result["prompt_cache_reuse_ratio"], 0.7)
        self.assertEqual(result["issues"], [])
        result = profile.analyze_snapshots(
            {"gateway": gateway_before, "native": native_before},
            {"gateway": gateway_after, "native": native_after}, 20,
        )
        self.assertTrue(any("observations" in issue for issue in result["issues"]))

    def test_gateway_restart_invalidates_queue_delta(self):
        before = {name: 0 for name in profile.GATEWAY_COUNTERS}
        after = dict(before)
        before["process_start_time_seconds"] = 1
        after["process_start_time_seconds"] = 2
        after["arcspot_inference_queue_wait_seconds_count"] = 20
        result = profile.analyze_snapshots(
            {"gateway": before, "native": {}},
            {"gateway": after, "native": {}}, 20,
        )
        self.assertIsNone(result["queue_wait_mean_seconds"])
        self.assertIn("Gateway restarted between snapshots", result["issues"])

    def test_native_restart_invalidates_cache_delta(self):
        before = {name: 0 for name in profile.NATIVE_COUNTERS}
        after = dict(before)
        before["process_start_time_seconds"] = 1
        after["process_start_time_seconds"] = 2
        after["llamacpp:prompt_tokens_total"] = 10
        after["llamacpp:prompt_tokens_cached_total"] = 20
        result = profile.analyze_snapshots(
            {"gateway": {}, "native": before},
            {"gateway": {}, "native": after}, 20,
        )
        self.assertIsNone(result["prompt_cache_reuse_ratio"])
        self.assertIn("Native server restarted between snapshots", result["issues"])

    def test_base_url_rejects_full_completion_endpoint(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            profile.base_url("http://127.0.0.1:8001/v1/chat/completions")
        self.assertEqual(profile.base_url("http://127.0.0.1:8001/"), "http://127.0.0.1:8001")

    def test_invalid_numeric_options_are_rejected(self):
        for option, value in (("--interval", "nan"), ("--rate-limit-refill", "0"), ("--cooldown", "-1")):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    profile.parse_args(["--benchmark", str(RUNNER), option, value])

    def test_existing_process_summary_is_exported_with_explicit_cpu_scale(self):
        result = {"benchmark_resource_metrics": {"processes": {
            "llama": {
                "identity": {"pid": 123, "name": "llama.exe"},
                "sample_status_counts": {"running": 2}, "sampling_errors": 0,
                "metrics": {
                    "cpu_percent": {"count": 2, "mean": 200, "max": 240},
                    "rss_bytes": {"mean": 1024 ** 2, "max": 2 * 1024 ** 2},
                },
            },
        }}}
        with patch.object(profile.os, "cpu_count", return_value=8):
            row = profile.process_rows(result)[0]
        self.assertEqual(row["cpu_percent_mean"], 200)
        self.assertEqual(row["cpu_host_normalized_percent_mean"], 25)
        self.assertEqual(row["rss_mib_mean"], 1)

    def test_missing_gpu_remains_unavailable(self):
        args = argparse.Namespace(no_gpu=False)
        with patch.object(profile.shutil, "which", return_value=None):
            telemetry = profile.Telemetry(args)
        self.assertEqual(telemetry.gpu_sample(), {})
        self.assertEqual(profile.summarize_resources([{"timestamp_utc": "now"}]), {})

    def test_gpu_query_has_bounded_runtime_and_parses_csv(self):
        args = argparse.Namespace(no_gpu=False, gpu_index=0, telemetry_timeout=2)
        with patch.object(profile.shutil, "which", return_value="nvidia-smi"):
            telemetry = profile.Telemetry(args)
        completed = subprocess.CompletedProcess([], 0, '"GPU, name", 66, 1129, 4096\n')
        with patch.object(profile.subprocess, "run", return_value=completed) as query:
            sample = telemetry.gpu_sample()
        self.assertEqual(sample["gpu_name"], "GPU, name")
        self.assertEqual(sample["gpu_utilization_percent"], 66)
        self.assertEqual(query.call_args.kwargs["timeout"], 2)


class FixtureServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), FixtureHandler)
        self.count = 0
        self.attempts = 0
        self.fail_at = None
        self.delay = 0.01
        self.lock = threading.Lock()


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, body, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path == "/props":
            self.send_body(json.dumps({"total_slots": 4, "model_path": "fixture.gguf"}).encode())
            return
        if self.path != "/metrics":
            self.send_body(b"{}", status=404)
            return
        with self.server.lock:
            count = self.server.count
        values = {name: 0 for name in profile.GATEWAY_COUNTERS + profile.NATIVE_COUNTERS}
        values.update({
            "arcspot_inference_queue_wait_seconds_count": count,
            "llamacpp:prompt_tokens_total": count * 4,
            "llamacpp:prompt_tokens_cached_total": count * 8,
            "llamacpp:prompt_seconds_total": count * 0.001,
            "llamacpp:tokens_predicted_total": count * 2,
            "llamacpp:tokens_predicted_seconds_total": count * 0.01,
            "arcspot_system_cpu_usage_percent": 20,
            "arcspot_process_cpu_usage_percent": 5,
            'arcspot_worker_max_concurrency{provider="llama_cpp",worker="local"}': 4,
        })
        body = "\n".join(f"{name} {value}" for name, value in values.items())
        self.send_body(body.encode(), content_type="text/plain")

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        with self.server.lock:
            self.server.attempts += 1
            attempt = self.server.attempts
        if attempt == self.server.fail_at:
            self.send_body(b'{"detail":"Rate limit exceeded. Try again later."}', status=429)
            return
        time.sleep(self.server.delay)
        with self.server.lock:
            self.server.count += 1
        event = {
            "choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 2, "prompt_tokens": 12, "total_tokens": 14},
        }
        body = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
        self.send_body(body, content_type="text/event-stream")


class RunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.server = FixtureServer()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.temporary = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temporary.cleanup()

    def run_experiment(self, *extra):
        url = f"http://127.0.0.1:{self.server.server_port}"
        command = [
            sys.executable, str(RUNNER), "--url", url, "--native-url", url,
            "--requests", "2", "--warmup", "1", "--concurrencies", "2",
            "--repeats", "1", "--initial-wait", "0", "--cooldown", "0",
            "--interval", "0.05", "--no-gpu", "--expected-worker-capacity", "4",
            "--output-dir", self.temporary.name, *extra,
        ]
        environment = {
            key: value for key, value in os.environ.items()
            if not key.lower().endswith("_proxy")
        }
        environment["NO_PROXY"] = "127.0.0.1,localhost"
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=30, env=environment,
        )
        experiments = list(Path(self.temporary.name).glob("profile-*/experiment.json"))
        manifest = json.loads(experiments[0].read_text()) if experiments else None
        return completed, manifest, experiments

    def test_real_benchmark_success_and_resource_monitor(self):
        self.server.delay = 1.05
        completed, manifest, paths = self.run_experiment("--monitor-process", f"backend={os.getpid()}")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual(manifest["status"], "completed")
        result = manifest["runs"][0]
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["telemetry"]["gateway_counter_deltas"]["arcspot_inference_queue_wait_seconds_count"], 3)
        self.assertEqual(result["telemetry"]["queue_wait_mean_seconds"], 0)
        self.assertAlmostEqual(result["telemetry"]["prompt_cache_reuse_ratio"], 2 / 3)
        self.assertEqual(result["gpu_status"], "disabled")
        self.assertGreater(result["benchmark_resource_metrics"]["sample_count"], 0)
        self.assertIn("backend", result["benchmark_resource_metrics"]["processes"])
        case_dir = paths[0].parent / result["directory"]
        self.assertTrue((case_dir / "processes.csv").is_file())
        self.assertTrue((case_dir / "resources.csv").is_file())
        self.assertTrue((paths[0].parent / "comparison.md").is_file())

    def test_partial_failure_with_benchmark_exit_zero_stops_matrix(self):
        self.server.fail_at = 1
        completed, manifest, _ = self.run_experiment("--warmup", "0", "--concurrencies", "2", "4")
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(len(manifest["runs"]), 1)
        result = manifest["runs"][0]
        self.assertEqual(result["benchmark_exit_code"], 0)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["benchmark_summary"]["requests_failed"], 1)

    def test_warmup_failure_preserves_diagnostics(self):
        self.server.fail_at = 1
        completed, manifest, paths = self.run_experiment()
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(manifest["status"], "failed")
        result = manifest["runs"][0]
        self.assertIsNone(result["benchmark_report"])
        case_dir = paths[0].parent / result["directory"]
        self.assertIn("429", (case_dir / "benchmark.log").read_text())
        self.assertTrue((case_dir / "after.json").is_file())
        self.assertTrue((case_dir / "profile.json").is_file())

    def test_capacity_mismatch_stops_before_inference(self):
        completed, manifest, _ = self.run_experiment("--expected-worker-capacity", "2")
        self.assertEqual(completed.returncode, 1)
        self.assertIsNone(manifest)
        self.assertEqual(self.server.attempts, 0)

    @unittest.skipUnless(os.name == "posix", "POSIX SIGINT integration check")
    def test_interrupt_preserves_snapshots_and_stops_benchmark(self):
        self.server.delay = 3
        url = f"http://127.0.0.1:{self.server.server_port}"
        environment = {
            key: value for key, value in os.environ.items()
            if not key.lower().endswith("_proxy")
        }
        command = [
            sys.executable, str(RUNNER), "--url", url, "--native-url", url,
            "--requests", "2", "--warmup", "1", "--repeats", "1",
            "--concurrencies", "2", "--initial-wait", "0", "--no-gpu",
            "--interval", "0.05", "--output-dir", self.temporary.name,
        ]
        runner = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=environment,
        )
        try:
            deadline = time.monotonic() + 10
            while self.server.attempts == 0 and runner.poll() is None:
                if time.monotonic() > deadline:
                    self.fail("Benchmark did not start")
                time.sleep(0.02)
            children = profile.psutil.Process(runner.pid).children(recursive=True)
            runner.send_signal(signal.SIGINT)
            stdout, stderr = runner.communicate(timeout=10)
            self.assertEqual(runner.returncode, 130, stdout + stderr)
            manifest_path = next(Path(self.temporary.name).glob("profile-*/experiment.json"))
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["status"], "interrupted")
            case = next(manifest_path.parent.glob("case-*"))
            self.assertTrue((case / "after.json").is_file())
            self.assertTrue((case / "resources.csv").is_file())
            self.assertTrue(all(not child.is_running() for child in children))
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.communicate()

    def test_repeats_reverse_concurrency_order(self):
        completed, manifest, _ = self.run_experiment("--warmup", "0", "--repeats", "2", "--concurrencies", "1", "2")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual([run["concurrency"] for run in manifest["runs"]], [1, 2, 2, 1])
        self.assertEqual(self.server.attempts, 8)


if __name__ == "__main__":
    unittest.main()
