# Benchmark evidence

This page traces each performance number in the [project README](../README.md#13-validation-and-performance)
to the script that measured it and to its raw data.

- **Published**: the raw file is in this directory and the number can be recomputed from it.
- **Pending**: the number was measured on the author's Windows host, but its raw output is not in the
  repository yet. Treat it as reported, not verifiable.
- **No raw file**: the tool only printed a summary, so there is nothing to publish.

| Experiment | Numbers in the README | Status |
|---|---|---|
| [Overload with the mock provider](#overload-with-the-mock-provider) | 14 successes, 6 × `503` | **Published** |
| [Single worker through the gateway](#single-worker-through-the-gateway) | 67.06 / 82.24 / 92.21 tokens/s, 900 / 900 requests | Pending |
| [Two-worker reliability](#two-worker-reliability) | 100 / 100 requests, 7.18 s, 3.63 s, 110.48 / 91.67 / 104.95 tokens/s | Pending |
| [In-flight faults](#in-flight-faults) | HTTP 200 after two attempts; 192 ms, 82 chunks, 84 SSE events | Pending |
| [Native prefill](#native-prefill) | 347–349 ms to about 13 ms, 267 of 268 tokens reused | Pending |
| [Native fixed-output decode](#native-fixed-output-decode) | 79.71 / 153.04 tokens/s | Pending |
| [Earlier streaming benchmark](#earlier-streaming-benchmark) | 74.7 tokens/s, 20 requests | Pending |
| Earlier live probe | 27 requests, 0.551 s average | No raw file |

## Overload with the mock provider

Raw data: [`mock-overload/overload_c20.json`](mock-overload/overload_c20.json).

This is a rerun from 2026-12-22 at revision `e2d5fed`, on a Linux container without a GPU. It gave the
same split as the original run. The mock provider sleeps between chunks, so the file is evidence of
admission behaviour and its timings say nothing about inference speed.

```bash
ARCSPOT_PROVIDER=mock ARCSPOT_MAX_CONCURRENCY=4 ARCSPOT_MAX_QUEUE_SIZE=10 \
  python -m uvicorn app.main:app --port 8000

python scripts/benchmark.py --url http://127.0.0.1:8000 --engine mock --model arcspot-chat \
  --requests 20 --concurrency 20 --warmup 0
```

Count the outcomes in the raw file:

```bash
python -c "import json, collections; print(collections.Counter(r['http_status'] for r in json.load(open('benchmarks/mock-overload/overload_c20.json'))['requests']))"
# Counter({200: 14, 503: 6})
```

The README sentence about a pool with one unreachable worker is a separate check and has no raw file here.

## Single worker through the gateway

Three runs of 100 requests at each client concurrency (1, 2 and 4), unique prompts, at most 64
completion tokens. Each README value is the median of the three run-level values in the reports written by
[`benchmark.py`](../scripts/benchmark.py):

| README column | Field in the report |
|---|---|
| Completion tokens/s | `summary.completion_tokens_per_second` = completion tokens of successful requests ÷ `batch_duration_seconds` |
| Client latency P50 | `summary.latency_seconds.p50` (nearest rank) |
| TTFT P50 | `summary.ttft_seconds.p50` (nearest rank) |

Each report also stores every request, so the summary can be recomputed.

## Two-worker reliability

| Number | Script | File |
|---|---|---|
| Distribution batch (40 requests, concurrency 4) | `benchmark.py` | its `arcspot_*.json` report |
| Unhealthy detection, 7.18 s | [`test_multiworker_isolation.ps1`](../scripts/test_multiworker_isolation.ps1) | `isolation-result.json`, `detection.json` |
| Isolation batch (20 requests, concurrency 2) | same | `arcspot_*.json`, `distribution.csv` |
| Recovery, 3.63 s | [`test_multiworker_recovery.ps1`](../scripts/test_multiworker_recovery.ps1) | `recovery-timeline.json` |
| Recovery batch (40 requests, concurrency 4) | same | `arcspot_*.json`, `distribution.csv` |

## In-flight faults

| Experiment | Script | Run |
|---|---|---|
| Non-streaming retry | [`profile_inflight_failover.py`](../scripts/profile_inflight_failover.py) | `20261206-210603-670790` |
| Interrupted stream | [`profile_stream_interruption.py`](../scripts/profile_stream_interruption.py) | `20261206-233053-232895` |

The [failover protocol](../docs/validation/inflight_failover_protocol.md) lists the files in a run.

## Native prefill

[`profile_prefill.py`](../scripts/profile_prefill.py) writes `comparison.csv` (medians per case) and one
`samples.csv` per case (individual requests). The [prefill protocol](../docs/prefill_experiments.md)
defines both.

## Native fixed-output decode

[`profile_native_decode_fixed.py`](../scripts/profile_native_decode_fixed.py), 12 requests of exactly 128 tokens
per concurrency level, one repetition. Throughput follows from the measured windows in the
[trace review](../docs/performance/ARCSPOT_execution_trace_review_20261206.md):
1,536 tokens ÷ 19.270 s = 79.71 tokens/s, and 1,536 ÷ 10.037 s = 153.03 tokens/s, which matches the
reported 153.04 within the rounding of the window. The run's `experiment.json` and per-request files are pending.

## Earlier streaming benchmark

`benchmark.py` with 20 requests, concurrency 1, 32 max tokens and no warmup; one `arcspot_*.json` report.

## What is removed before publishing

Usernames, host names, absolute local paths, process command lines and credentials are removed or replaced
with a placeholder such as `<project>`. Measurements, timestamps and request outcomes are not edited.
A run that is published after such a change says so in its section. `tests/test_benchmark_evidence.py` rejects
files in this directory that contain local paths.
