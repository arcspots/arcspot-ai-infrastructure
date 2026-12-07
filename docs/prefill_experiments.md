# Automated prefill and cache comparison

`scripts/profile_prefill.py` automates the native measurements previously run in PowerShell. It uses utilities from the previously installed `scripts/profile_inference.py` to capture counters, validate the URL and write reports.

## Installation and execution

Save `arcspot-prefill-update.zip` in the project root and run this block in the benchmark terminal.

```powershell
Set-Location Z:\arcspot_ai_infrastructure

Expand-Archive `
    -LiteralPath .\arcspot-prefill-update.zip `
    -DestinationPath . `
    -Force

.\.venv\Scripts\python.exe .\scripts\profile_prefill.py `
    --word-counts 16 96 256 `
    --cache-modes off on `
    --requests 5 `
    --warmup 1 `
    --repeats 3 `
    --max-tokens 8 `
    --slot 0
```

The backend must be available at `http://127.0.0.1:9931`. Use `--native-url` for another address. The selected slot is checked against the backend's published `total_slots`. The context reported by `/props` is used for initial size validation. Truncated responses or effective input shorter than the tokenized text stop the experiment.

The default run contains 18 cases: three input sizes, two cache modes and three repetitions. Each case has one warmup and five measurements, totaling 90 measurements and 18 warmups. Calls are sequential. Each prompt size repeats the word `alpha`, using the same text as the earlier manual experiments.

Each request body sets `cache_prompt`, `id_slot`, `temperature=0`, `seed=42` and the `n_predict` budget. Actual generated tokens remain recorded for every response.

Cache mode order is reversed on alternating repetitions. Each case performs its own warmup using its selected cache mode. For repeatable comparisons, reserve the selected slot for the experiment and track the processed and reused tokens actually reported by the backend.

## Results

The runner displays the directory created under `results/prefill-...`.

| File | Contents |
|---|---|
| `experiment.json` | Configuration, run state, observable backend properties and per-case results |
| `comparison.csv` | One row per case with median prefill, generation and client times, and token counts |
| `comparison.md` | Measurement tables and paired cache-off/cache-on comparisons |
| `tokenization-*.json` | Tokenizer responses for the texts used |
| `case-.../request.json` | Parameters and prompt sent to the backend |
| `case-.../response-*.json` | Original response bodies, including warmups and returned HTTP errors |
| `case-.../samples.csv` | Individual measurements labeled as `warmup` or `measured` |
| `case-.../before.json` and `after.json` | Selected native counters before and after the case |
| `case-.../case.json` | Case state, samples, summary, warnings and counter deltas |

Medians use `statistics.median` over each case's measured samples. Statistics include minimum and maximum values. Warmups are labeled in the files and included in native counter deltas.

Client time covers the HTTP call and reading and parsing JSON. The response file is written after this measurement. `prefill_ms` and `generation_ms` are backend-reported timings. Output length is checked against the requested budget; responses that finish before the limit retain their actual counts.

Enabled caching may produce partial reuse. Check `processed_tokens` and `cached_tokens`. In `off` mode, the runner requires zero reused tokens. In `on` mode, a median of zero reuse produces a case warning.

Prefill speedup is the ratio of `off` and `on` medians for the same size and repetition. Client time reduction is also computed per pair. Calculations with a zero denominator are reported as `N/A`.

## Failures and interruption

HTTP failures, invalid timing fields, reuse with caching disabled, or input/output limit violations stop execution with code 1. Received bodies and completed measurements remain in the files. A failure during a round sets both case and experiment state to `failed`.

`Ctrl+C` records `interrupted`, preserves completed measurements and returns 130. The server may finish a request it has already received. Complete response files are written as soon as responses arrive.

## Scope

This measurement characterizes the native `/completion` endpoint, raw text processing and generation in the selected slot. Earlier gateway and streaming measurements remain references for the full application path.

The model remains loaded throughout the experiment. Execution warmup and prompt reuse have separate controls. Thermal state, clocks and other host activity can still vary between cases. Server counters cover traffic received between snapshots.

The context exposed by the backend is recorded and used for initial validation. Effective limits for each call also depend on server configuration. This version was prepared against the fields returned by the tested llama.cpp build and requires the timings `prompt_n`, `cache_n`, `prompt_ms`, `predicted_n` and `predicted_ms`.

## Local validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover `
    -s tests -p "test_profile*.py" -v
```

The original local validation of both runners passed 34 tests using the original benchmark, the supplied resource monitor and fixture HTTP endpoints. Checks cover warmup exclusion, actual token counts, cache interpretation, HTTP errors with partial data, interruption, slot and context validation, and exclusion of disk writes from client time.

Syntax was checked for Python 3.11. At the time this guide was written, a GTX 1050 run of the new runner and the full repository suite were still pending validation in the project environment.
