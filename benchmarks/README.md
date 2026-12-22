# Benchmark evidence

This page traces each performance number in the [project README](../README.md#13-validation-and-performance)
to the script that measured it and to its raw data.

- **Published**: the raw files are in this directory and the number can be recomputed from them.
  [`tests/test_benchmark_evidence.py`](../tests/test_benchmark_evidence.py) does that on every CI run.
- **No raw file**: the tool only printed a summary, so there is nothing to publish.

| Experiment | Numbers in the README | Raw data |
|---|---|---|
| [Single worker through the gateway](#single-worker-through-the-gateway) | 67.06 / 82.24 / 92.21 tokens/s, 900 / 900 requests | [`gateway-single-worker/`](gateway-single-worker) |
| [Two-worker reliability](#two-worker-reliability) | 100 / 100 requests, 7.18 s, 3.63 s, 110.48 / 91.67 / 104.95 tokens/s | [`two-worker/`](two-worker) |
| [In-flight faults](#in-flight-faults) | HTTP 200 after two attempts; 192 ms, 82 chunks, 84 SSE events | [`inflight-faults/`](inflight-faults) |
| [Native prefill](#native-prefill) | 347–349 ms to about 13 ms, 267 of 268 tokens reused | [`native-prefill/`](native-prefill) |
| [Native fixed-output decode](#native-fixed-output-decode) | 79.71 / 153.04 tokens/s | [`native-decode/`](native-decode) |
| [Earlier streaming benchmark](#earlier-streaming-benchmark) | 74.7 tokens/s, 20 requests | [`early-streaming/`](early-streaming) |
| [Overload with the mock provider](#overload-with-the-mock-provider) | 14 successes, 6 × `503` | [`mock-overload/`](mock-overload) |
| [In-process C++ baseline](#in-process-c-baseline) | Three layers: 40.6 / 37.4 / 37.1 and 71.4 / 69.4 / 65.6 tokens/s | [`native/`](native) |
| [Tuning experiments](#tuning-experiments) | 0 / 120 → 120 / 120 requests, 3.1× to 3.2× throughput, 3.5 requests/s, 1.95× / 4.7× | [`tuning/`](tuning) |
| Earlier live probe | 27 requests, 0.551 s average | No raw file |
| Pool with one unreachable worker | All requests routed to the healthy one | No raw file |

Except for the mock overload run and the C++ baseline, everything was measured on one Windows 10 host with a GTX 1050,
Qwen2.5-0.5B-Instruct (GGUF Q4_K_M) and llama.cpp with Vulkan. Timestamps in the files are UTC; the dates in
file names are local time (UTC−3). Some reports have the hardware label "Not specified" because the option was not set;
for the earlier streaming benchmark, this means the file does not show whether the model ran on the GPU.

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

## Single worker through the gateway

Raw data: [`gateway-single-worker/`](gateway-single-worker), run `profile-20261206-151624-850373` of
[`profile_inference.py`](../scripts/profile_inference.py): one benchmark report per `case-*` directory, plus
`comparison.csv` and `experiment.json` (configuration and telemetry).

Three runs of 100 requests at each client concurrency (1, 2 and 4), unique prompts, at most 64
completion tokens. Each README value is the median of the three run-level values, taken separately for each column, in the reports written by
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
| Distribution batch (40 requests, concurrency 4) | [`benchmark.py`](../scripts/benchmark.py) | [`two-worker/distribution/`](two-worker/distribution) |
| Unhealthy detection, 7.18 s | [`test_multiworker_isolation.ps1`](../scripts/test_multiworker_isolation.ps1) | `observed_detection_seconds` in [`isolation-result.json`](two-worker/isolation/isolation-result.json); samples in `detection.json` |
| Isolation batch (20 requests, concurrency 2) | same | [`two-worker/isolation/`](two-worker/isolation) |
| Recovery, 3.63 s | [`test_multiworker_recovery.ps1`](../scripts/test_multiworker_recovery.ps1) | `gateway_recovery_seconds_observed` in [`recovery-result.json`](two-worker/recovery/recovery-result.json); samples in `recovery-timeline.json` |
| Recovery batch (40 requests, concurrency 4) | same | [`two-worker/recovery/`](two-worker/recovery) |

Each batch has the client report (`arcspot_*.json`) and the gateway's per-worker attempt counts (`distribution.csv`).

## In-flight faults

| Experiment | Script | Raw data |
|---|---|---|
| Non-streaming retry | [`profile_inflight_failover.py`](../scripts/profile_inflight_failover.py) | [`non-streaming/`](inflight-faults/non-streaming), run `20261206-210603-670790` |
| Interrupted stream | [`profile_stream_interruption.py`](../scripts/profile_stream_interruption.py) | [`streaming/`](inflight-faults/streaming), run `20261206-233053-232895` |

The published files are enough to repeat both request audits offline, from the repository root:

```bash
python -c "from pathlib import Path; from scripts.profile_inflight_failover import verify_saved_request as v; print(v(Path('benchmarks/inflight-faults/non-streaming'))['functional_failover_passed'])"
python -c "from pathlib import Path; from scripts.finalize_stream_interruption import audit_saved_request as a; print(a(Path('benchmarks/inflight-faults/streaming'))['request_contract_passed'])"
# True, True
```

The [failover protocol](../docs/validation/inflight_failover_protocol.md) explains the files. Host snapshots, backend
logs and helper input/output are not published because they contain local paths and process command lines, so the
process identity checks in `result.json` cannot be repeated from here.

## Native prefill

Raw data: [`comparison.csv`](native-prefill/comparison.csv) (medians per case) and
[`experiment.json`](native-prefill/experiment.json) (every sample), written by
[`profile_prefill.py`](../scripts/profile_prefill.py). The README row is the 256-word input, which is 268 tokens.
The [prefill protocol](../docs/prefill_experiments.md) defines the fields.

## Native fixed-output decode

Raw data: [`comparison.csv`](native-decode/comparison.csv) and
[`experiment.json`](native-decode/experiment.json) (every response), written by
[`profile_native_decode_fixed.py`](../scripts/profile_native_decode_fixed.py): 12 requests of exactly 128 tokens per
concurrency level, one repetition. Throughput is 1,536 tokens divided by `measured_duration_seconds`.
The Windows trace (415 MiB) recorded at the same time is not published; the
[trace review](../docs/performance/ARCSPOT_execution_trace_review_20261206.md) describes it.

## Earlier streaming benchmark

`benchmark.py` with 20 requests, concurrency 1, 32 max tokens and no warmup:
[`arcspot_llamacpp_c1_20261125_005336.json`](early-streaming/arcspot_llamacpp_c1_20261125_005336.json).

## In-process C++ baseline

Raw data: [`native/results/`](native/results). The [benchmark's own page](native/README.md) has the program, the method
and every table. It was measured on a shared cloud VM without a GPU, so do not compare it with the GTX 1050 runs.

## Tuning experiments

Eight comparisons on the GTX 1050, one directory each. The [tuning review](../docs/performance/tuning.md) has the results
and the reasons, and [`tests/test_tuning_evidence.py`](../tests/test_tuning_evidence.py) recomputes its numbers.

| Directory | Compares | Script |
|---|---|---|
| [`kv-context/`](tuning/kv-context) | 2,048 and 4,096-token context | [`benchmark.py`](../scripts/benchmark.py), straight to llama.cpp |
| [`prompt-cache/`](tuning/prompt-cache) | Cache disabled, cold and warm; unique and fixed prompts | same |
| [`continuous-batching/`](tuning/continuous-batching) | Off and on | same |
| [`open-loop/`](tuning/open-loop) | Offered load from 3 to 4 requests/s | `benchmark.py`, through the gateway |
| [`cpu-gpu/`](tuning/cpu-gpu) | CPU and Vulkan | [`profile_prefill.py`](../scripts/profile_prefill.py) |
| [`gpu-clocks/`](tuning/gpu-clocks) | GPU performance states P3 and P0 | same |
| [`ubatch/`](tuning/ubatch) | Micro-batch of 512, 256 and 128 tokens | same; `gateway/` uses `benchmark.py` |
| [`threads/`](tuning/threads) | Baseline and two CPU threads | [`profile_native_decode_fixed.py`](../scripts/profile_native_decode_fixed.py) |

Files were renamed after the setting they measure. This is a selection: shorter, repeated and exploratory runs from the
same weeks are not published.

## vLLM on two GPUs

[`vllm/`](vllm) has a test kit and its guide. It has not run on real GPUs yet, so there are no results.

## What was changed before publishing

In the `experiment.json` files of the single worker, prefill and decode runs, and in the `cpu-gpu`, `gpu-clocks`,
`ubatch` and `threads` files of the tuning experiments, the user profile directory was replaced with
`<home>` and the project directory with `<project>`. Nothing else was edited: measurements, timestamps and
request outcomes are as the scripts wrote them. The tests reject files in this directory that contain local paths.
