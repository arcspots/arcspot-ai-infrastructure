# Native llama.cpp benchmark

`arcspot-llama-bench` is a C++17 program that links llama.cpp and measures inference inside its own
process. There is no HTTP, no JSON and no Python in the measured path, so its numbers are the baseline
for what `llama-server` and the ARCSPOT gateway add on top.

It measures every combination of prompt length, parallel sequences, physical batch size and KV cache
type, and writes a JSON report that keeps each raw sample.

## Build

Requirements: CMake 3.20 or newer, Git and a C++17 compiler. The first configure downloads
llama.cpp `v1.2.0`, and the build stops if that tag no longer points to the expected commit.

**Windows** (Visual Studio 2022 or newer with "Desktop development with C++"), from the repository root:

```powershell
cmake -S benchmarks/native -B build/native
cmake --build build/native --config Release --parallel 4
ctest --test-dir build/native -C Release --output-on-failure
```

The program is `build\native\bin\Release\arcspot-llama-bench.exe`.

**Linux:**

```bash
cmake -S benchmarks/native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
ctest --test-dir build/native --output-on-failure
```

The program is `build/native/bin/arcspot-llama-bench`.

To use the GPU through Vulkan, install the Vulkan SDK, add `-DGGML_VULKAN=ON` to the first command and
run with `--gpu-layers 99`. This option belongs to llama.cpp; the published results below are CPU only.

## Run

Download a small model once (469 MiB):

```bash
curl -L -o qwen2.5-0.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

In Windows PowerShell, write `curl.exe` instead of `curl`. Then:

```bash
build/native/bin/arcspot-llama-bench --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --prompt-tokens 128,512 --parallel 1,4 --kv-type f16,q8_0 \
  --hardware "<your CPU/GPU>" --output native.json
```

`--help` lists every option. Close other programs first and keep a laptop on mains power.

## What is measured

| Metric | Definition |
|---|---|
| Prompt tokens/s | Prompt tokens of all sequences divided by the time to process them |
| Generation tokens/s | Tokens after the first one, over all sequences, divided by the decode time |
| TTFT | Start of the prompt to the first token, per sequence |
| ITL (inter-token latency) | Duration of one decode step, which gives each sequence one token |
| Cached TTFT | TTFT when the whole prompt except its last token is still in the KV cache |
| KV state | Size of the cached prompt when serialized by llama.cpp |
| Memory | Resident memory after each case, and the process peak so far. Includes model pages mapped from disk |

- Prompts are random vocabulary tokens from a fixed seed, so every platform processes the same input.
- Sampling is greedy and end-of-text is ignored, so every case generates the same number of tokens.
- One physical batch is submitted per call and synchronised before the clock is read, which also keeps
  the timing correct on GPU backends.
- Each case gets a new context and one discarded warmup repetition.
- Percentiles use the nearest-rank method, as in `scripts/benchmark.py`.

## Results

Measured on 2026-12-22 on a **shared cloud VM with 4 vCPUs** (Intel Xeon 2.10 GHz, 15 GB RAM, no GPU),
with Qwen2.5-0.5B-Instruct Q4_K_M, 4 threads and 64 generated tokens. These are not numbers from the
GTX 1050 machine used elsewhere in this repository.

Raw data: [`results/2026-12-22-xeon-4vcpu`](results/2026-12-22-xeon-4vcpu).

> [!IMPORTANT]
> The VM is noisy. The same case (512-token prompt, one sequence) ranged from 260 to 345 prompt tokens/s
> over the session. Differences below about 25% in the tables should not be read as real effects.

### Prompt length, parallelism and KV cache type

Median of five repetitions, `ubatch` 512:

| KV type | Prompt | Parallel | Prompt tokens/s | Generation tokens/s | TTFT P50 | ITL P50 | ITL P95 | Cached TTFT P50 | KV state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f16 | 128 | 1 | 346 | 55 | 370 ms | 17.7 ms | 22.4 ms | 18 ms | 1.5 MiB |
| f16 | 128 | 4 | 360 | 139 | 1,422 ms | 28.4 ms | 32.9 ms | 28 ms | 6.0 MiB |
| f16 | 512 | 1 | 345 | 51 | 1,485 ms | 19.4 ms | 22.6 ms | 20 ms | 6.0 MiB |
| f16 | 512 | 4 | 289 | 109 | 3,700 ms | 35.7 ms | 45.9 ms | 43 ms | 24.0 MiB |
| f16 | 1,024 | 1 | 304 | 47 | 3,366 ms | 20.6 ms | 24.2 ms | 20 ms | 12.0 MiB |
| f16 | 1,024 | 4 | 317 | 101 | 6,506 ms | 37.9 ms | 45.6 ms | 42 ms | 48.0 MiB |
| q8_0 | 128 | 1 | 344 | 55 | 372 ms | 17.9 ms | 21.3 ms | 18 ms | 0.8 MiB |
| q8_0 | 128 | 4 | 347 | 133 | 1,473 ms | 29.7 ms | 37.6 ms | 28 ms | 3.2 MiB |
| q8_0 | 512 | 1 | 326 | 49 | 1,570 ms | 20.1 ms | 22.9 ms | 21 ms | 3.2 MiB |
| q8_0 | 512 | 4 | 323 | 109 | 3,419 ms | 35.1 ms | 43.0 ms | 35 ms | 12.8 MiB |
| q8_0 | 1,024 | 1 | 309 | 44 | 3,317 ms | 22.3 ms | 26.7 ms | 24 ms | 6.4 MiB |
| q8_0 | 1,024 | 4 | 289 | 91 | 7,246 ms | 44.1 ms | 53.6 ms | 41 ms | 25.5 MiB |

What holds up despite the noise:

- **Batching four sequences more than doubles generation throughput** (2.1 to 2.5 times), while each
  sequence waits 1.6 to 2.0 times longer for its next token.
- **Prefill gains nothing from parallel sequences**: the CPU is already saturated by one prompt, so
  TTFT grows with the total number of waiting prompt tokens.
- **Reusing the KV cache removes the prefill**: with 1,024 tokens, TTFT falls from 3.4 s to 20 ms, about
  the cost of one decode step.
- **A `q8_0` KV cache takes 47% less memory** than `f16`. Any speed difference is within the noise.

### Physical batch size

Prompt tokens/s for one 512-token prompt, three rounds:

| ubatch | Round 1 | Round 2 | Round 3 |
|---:|---:|---:|---:|
| 32 | 259.2 | 224.1 | 268.6 |
| 128 | 284.8 | 304.7 | 312.3 |
| 512 | 285.5 | 312.6 | 335.6 |

A physical batch of 32 was the slowest in every round. 128 and 512 are too close to separate here.

### Check against llama-bench

llama.cpp's own `llama-bench`, built from the same commit and run right after this benchmark in each round:

| Test | This benchmark, median of 3 rounds | `llama-bench`, median of 3 rounds |
|---|---:|---:|
| 512-token prompt | 312.6 tokens/s | 318.0 tokens/s |
| 64 generated tokens | 50.3 tokens/s | 54.5 tokens/s |

The differences, 2% and 8%, are smaller than the variation between rounds.

## Compared with the Python gateway

The same model, thread count, prompt length (104 tokens) and output length (64 tokens) were measured at
three layers. Three rounds alternated between the layers.

| Concurrency | Layer | Runs | Output tokens/s | TTFT P50 | Time per output token P50 |
|---:|---|---:|---:|---:|---:|
| 1 | in-process | 3 | 40.6 | 359 ms | 19.7 ms |
| 1 | llama-server | 3 | 37.4 | 418 ms | 20.5 ms |
| 1 | gateway | 3 | 37.1 | 365 ms | 20.9 ms |
| 4 | in-process | 3 | 71.4 | 1467 ms | 34.7 ms |
| 4 | llama-server | 3 | 69.4 | 1255 ms | 38.2 ms |
| 4 | gateway | 3 | 65.6 | 1072 ms | 41.6 ms |

| Layer | Path |
|---|---|
| in-process | This benchmark calling llama.cpp directly |
| llama-server | `scripts/benchmark.py` over HTTP to `llama-server` |
| gateway | `scripts/benchmark.py` over HTTP to the gateway, which calls the same `llama-server` |

How to read it:

- **Output tokens/s** is the fair comparison: all output tokens divided by the whole duration, prefill
  included. From in-process to gateway it fell by 9% with one client and 8% with four.
- **This run cannot resolve the gateway's own cost.** With one client the gateway even shows a lower TTFT
  than the server behind it, which only noise can explain. The gateway's log gives a direct figure:
  admission and routing took a median of 0.1 ms per request.
- **TTFT with four clients is not like for like.** The native run submits four prompts at once and waits
  for all of them. HTTP requests arrive one by one and share batches with sequences already generating.
- The client, gateway and server shared the same four vCPUs, so part of the difference is competition for
  the CPU.

To repeat it, start the server and the gateway with matching limits:

```bash
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --port 9931 -t 4 -np 4 -c 2048 -b 512 -ub 512 \
  --no-kv-unified --no-cache-prompt --cache-ram 0

ARCSPOT_PROVIDER=llama_cpp LLAMA_CPP_STREAM_INCLUDE_USAGE=true \
ARCSPOT_MAX_CONCURRENCY=4 ARCSPOT_WORKER_MAX_CONCURRENCY=4 ARCSPOT_RATE_LIMIT_CAPACITY=100000 \
  uvicorn app.main:app --port 8000
```

Prompt caching is off because the native figure is a full prefill. Run `scripts/benchmark.py` with
`--prompt-mode unique --max-tokens 64` against ports 9931 and 8000, run the native benchmark with the
`prompt_tokens` value the gateway reports, and compare:

```bash
python scripts/compare_native_gateway.py --native native.json --server server.json --gateway gateway.json
```

Each option accepts several files, which count as repeated runs. The script refuses reports whose prompt
lengths differ by more than 5% or whose answers stopped before `max_tokens`.

## Code layout

| File | Responsibility |
|---|---|
| `src/options.*` | Command line and the grid of cases |
| `src/runner.*` | Model, context, batches and timing |
| `src/report.*`, `src/json.hpp` | Summaries, console table and JSON report |
| `src/stats.hpp`, `src/memory.*` | Percentiles; resident memory on Windows and Linux |
| `tests/unit_tests.cpp` | Statistics, option parsing, JSON and throughput arithmetic |
| `tests/make_tiny_model.cpp` | Writes a 470 KB random-weight GGUF so CI can run the real program without a download |
