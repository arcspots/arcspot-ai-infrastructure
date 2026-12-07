# ARCSPOT inference experiments

`scripts/profile_inference.py` runs the existing `scripts/benchmark.py` and produces a comparison across runs. Process CPU and RAM collection uses the `ResourceMonitor` already integrated into the benchmark.

## Installation

Extract the package into `Z:\arcspot_ai_infrastructure`. It contains the runner, its regression tests and this guide. Use the project's virtual environment with the dependencies from `requirements.txt` installed.

Keep the gateway on port 8001 and llama.cpp on port 9931 during the experiment. For this comparison, the gateway was configured with global admission capacity 4 and worker capacity 4. The backend exposed four slots.

## First run

Run the complete block in the benchmark terminal. PID 11064 refers to the `llama` process identified during earlier tests. Check the process before starting.

```powershell
Set-Location Z:\arcspot_ai_infrastructure

Get-Process -Id 11064 -ErrorAction Stop |
    Select-Object Id, ProcessName

.\.venv\Scripts\python.exe .\scripts\profile_inference.py `
    --concurrencies 2 4 `
    --requests 20 `
    --repeats 1 `
    --expected-worker-capacity 4 `
    --monitor-process llama=11064 `
    --hardware "GTX 1050 / Vulkan" `
    --rate-limit-capacity 60 `
    --rate-limit-refill 1
```

The runner displays the experiment directory at startup. Defaults use model `arcspot-chat`, engine `llama_cpp`, prompt mode `unique`, two warmup requests and an output budget of 32 tokens. Pass a base URL, such as `http://127.0.0.1:8001`.

The hardware label is an operator-supplied description. Worker capacity comes from metrics and can be checked with `--expected-worker-capacity`. This option requires every published worker to have the specified capacity. Verify global admission configuration when starting the gateway.

The existing monitor registers the PID again for each run. Exited or inaccessible processes and reused PIDs are reported in monitoring data. Check `processes.csv` and `benchmark_resource_metrics` for sample coverage.

## Intervals and rate limiting

Rate limiter parameters are operator-supplied assumptions. For the observed defaults, use capacity 60 and a refill rate of 1 request per second.

The automatic initial wait is `capacity / refill + 1` seconds. Between runs, it is `min(requests + warmup, capacity) / refill + 1` seconds. This conservative calculation assumes the client has access to that budget during the experiment. Other consumers sharing the limit may affect the run.

Warmup requests also consume the budget. A load larger than the bucket capacity may exhaust it during a run. The optional `--rate` argument forwards the arrival rate to the benchmark's open-loop mode. That mode can also record drops when client concurrency is exhausted.

`--initial-wait` and `--cooldown` allow explicit wait intervals. Zero is useful for local tests with a fixture server.

## Output files

Each experiment has a unique directory under `results/profile-...`.

| File | Contents |
|---|---|
| `experiment.json` | Run state, arguments, environment, observed capacities and run results |
| `comparison.csv` | Per-run comparison metrics, including token coverage, queue, cache and resources |
| `comparison.md` | Throughput, latency, TTFT and cache table |
| `case-.../benchmark.log` | Original benchmark output and errors |
| `case-.../arcspot_*.json` | Original benchmark report with individual request results |
| `case-.../before.json` and `after.json` | Snapshots of selected gateway and backend counters |
| `case-.../resources.csv` | Time-series samples from gateway, backend and selected GPU metrics |
| `case-.../processes.csv` | Process CPU and RAM statistics recorded by the existing monitor |
| `case-.../profile.json` | Consolidated run result, GPU availability and telemetry issues |

`processes.csv` is produced when the report contains the process monitoring structure. Interrupted runs preserve snapshots and samples collected before interruption. Failed warmup can stop the benchmark before it creates its JSON report. The failure log and profile remain available.

Percentiles are preserved per run. P50, P95 and P99 values from different runs remain individually identified in the comparison.

## Measurement scope

- The benchmark summary and its `ResourceMonitor` measure the phase after warmup.
- Queue and cache deltas include warmup and measured requests. They cover traffic observed by the servers between the two snapshots.
- External resource collection starts with the benchmark process. It may cover startup, warmup and completion. Each sample records whether the process was still active when collection finished.
- The sampling interval is a target. Timestamps and `collection_duration_seconds` show the actual cadence. Collection adds work to the machine.
- `gpu_status` is `available`, `unavailable` or `disabled`. Missing data is represented as `null`, empty fields or `N/A`. `--no-gpu` disables NVIDIA queries. `--gpu-index` selects a device index, defaulting to 0.
- Original process CPU follows the psutil scale and may exceed 100%. The `cpu_host_normalized_percent_*` columns divide this value by the host's logical processor count. These columns allow comparison with earlier manually normalized measurements.
- GPU memory and utilization describe the selected device and include other applications using it.
- Prompts receive a per-run identifier. The `unique` mode also uses the existing benchmark's per-request identifier. Prefixes may still be reused. Cache percentage is calculated from native counter deltas.
- Detectable server restarts and counter regressions produce telemetry issues. Comparing queue observations with the expected request count helps identify shared traffic or failures. Check `telemetry.issues` and `telemetry_warnings`.

## Failures and interruption

A run receives `passed` only when the benchmark process exits with code zero, produces a valid report and reports success for every requested request. Partial failures and failed warmup stop the sequence with exit code 1. This accounts for the current benchmark behavior, which can write JSON containing failures while returning zero.

Missing optional telemetry is recorded. Inference success and collection coverage have separate report fields.

`Ctrl+C` stops the benchmark subprocess and its descendants while preserving available snapshots and results. The manifest records `interrupted`, and the runner returns 130.

## Repetitions and further experiments

Use `--repeats 3` for three repetitions of each concurrency level. Concurrency order is reversed on alternating repetitions. Use `--prompt-modes fixed unique` to compare prompt modes.

Use `--max-tokens 32 128` to explore generation budgets. This value is a limit. Check the actual generated count in `completion_tokens_total` and individual results. The server and model must support the requested budget.

A longer `--prompt` can be supplied to study input processing. Record actual token counts and cache reuse when interpreting TTFT. Native generation-time counters retain their original names and values for analysis.

## Validation

Tests use local fixture endpoints and the original benchmark. Run them from the project root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover `
    -s tests -p test_profile_inference.py -v
```

Checks covered SSE success, partial failure with a zero process exit code, HTTP 429 during warmup, diagnostic preservation, capacity mismatch, alternating repetitions, missing or reset counters, existing monitor export and NVIDIA telemetry handling. SIGINT validation is POSIX-specific and is skipped on Windows.

The original local validation used the supplied files and a fixture server. At the time this guide was written, a real Windows run on the GTX 1050 and the full repository suite were still pending.
