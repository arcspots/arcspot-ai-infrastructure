# Tuning llama.cpp on a 4 GB GPU

What was tuned on one worker, how much it changed, and why. Three of the eight experiments did not help, and they are
here too.

Every number comes from raw data in [`benchmarks/tuning/`](../../benchmarks/tuning), and
[a test](../../tests/test_tuning_evidence.py) recomputes it from the individual requests.

## Results

| Experiment | Before | After | Change | Decision |
|---|---:|---:|---:|---|
| [KV context 2048 → 4096](#1-kv-context-all-requests-failed-at-concurrency-4), 648-token prompts, concurrency 4 | 0 / 120 succeeded | 120 / 120 | Failure removed | Size context by tokens, not by slots |
| [Prompt cache](#2-prompt-cache-three-times-the-throughput), same prompts sent again | 1.04 requests/s | 3.24 and 3.37 requests/s | 3.1× and 3.2× | Keep on |
| [Offered load](#3-offered-load-where-the-worker-saturates), 3.75 → 3.5 requests/s | P95 1.380 s | P95 0.560 s | −59% | Run at 3.5 requests/s |
| [CPU → GPU](#4-cpu-against-gpu) | Decode 3,114 ms, prefill 1,680 ms | 1,594 ms, 356 ms | 1.95×, 4.7× | Use the GPU |
| [GPU clocks, P3 → P0](#5-gpu-clocks) | Decode 122.2 ms, prefill 475.2 ms | 87.8 ms, 356.1 ms | 1.39×, 1.33× | Check the clocks before measuring |
| [Micro-batch 512 → 256](#6-micro-batch-size-a-gain-that-did-not-survive), 268 tokens | 358.2 ms | 309.1 ms | −13.7% native, none through the gateway | Keep the default |
| [Continuous batching](#7-continuous-batching-no-difference-here) | 3.91 requests/s | 3.83 requests/s | Within noise | Keep the default (on) |
| [CPU threads → 2](#8-cpu-threads-no-difference-when-the-gpu-does-the-work) | 149.6 tokens/s | 144.1 tokens/s | Within noise | No reason to change it for speed |

**Setup.** Acer Nitro 5, Intel i5-8300H, GTX 1050, Windows 10. Qwen2.5-0.5B-Instruct (GGUF Q4_K_M) on llama.cpp with
Vulkan, 99 GPU layers, four slots sharing one KV cache, and a 2,048-token context unless stated otherwise. Load tests ask
for 32 output tokens. Measured between 2026-11-28 and 2026-12-06.

## 1. KV context: all requests failed at concurrency 4

With a long prompt, the server worked at concurrency 1, 2 and 3 and failed completely at 4, with
`Context size has been exceeded`:

| Context | Concurrency | Tokens needed at once | Succeeded |
|---:|---:|---:|---:|
| 2048 | 1 | 680 | 4 / 4 |
| 2048 | 2 | 1,360 | 12 / 12 |
| 2048 | 3 | 2,040 | 12 / 12 |
| 2048 | 4 | 2,720 | **0 / 120**, and 0 / 8 when repeated |
| 4096 | 4 | 2,720 | 8 / 8, then **120 / 120** |

**Why.** The four slots share the context. Each request needs 648 prompt tokens plus 32 output tokens. Three requests
fit in 2,048 tokens with 8 to spare, and the fourth does not. As a check, a shorter prompt (408 tokens, so 1,760 in total)
succeeded at concurrency 4 with the original context.

**Cost of the fix.** This model stores 24 layers × 2 KV heads × 64 values, for keys and for values. At 16 bits that is
12 KiB per token, so 2,048 more tokens take about 24 MiB. This is a calculation, not a measurement.

**What it led to.** Free slots do not mean that a request fits. The gateway now has
[token budgets](../../README.md#64-token-budgets): it reserves prompt plus output tokens on a worker, so a fourth request
like these would not be sent to a worker with no room for it.

The prompt token counts come from the server log, which is not published. The outcomes are in
[`kv-context/`](../../benchmarks/tuning/kv-context).

## 2. Prompt cache: three times the throughput

120 long prompts at concurrency 4, with a 4,096-token context:

| Run | Requests/s | Latency P95 | TTFT P50 |
|---|---:|---:|---:|
| Cache disabled | 1.04 | 3.885 s | 2.235 s |
| Cache on, prompts never seen | 1.00 | 4.369 s | 2.365 s |
| Cache on, same prompts again | 3.37 | 1.213 s | 0.327 s |
| Cache on, repeated once more | 3.24 | 1.261 s | 0.375 s |

**Why.** Without reuse, prefill is more than half of each request. When the prefix is already in the KV cache, that work
disappears and mostly decode is left.

**When it helps.** Only when requests repeat a prefix, such as a system prompt or a conversation history. Prompts never
seen gained nothing. The effect also grows with the prompt. Repeating one prompt instead of sending unique ones gave
2.88 → 3.75 requests/s with short prompts (1.3×), and 1.87 → 3.59 with medium ones (1.9×).

Raw data: [`prompt-cache/`](../../benchmarks/tuning/prompt-cache).

## 3. Offered load: where the worker saturates

Requests arrive at a fixed rate, whether or not earlier ones have finished. This shows queueing that a closed loop hides,
because closed-loop clients slow down together with the server.

| Offered requests/s | Served requests/s | Succeeded | Latency P50 | Latency P95 | TTFT P95 |
|---:|---:|---:|---:|---:|---:|
| 3.0 | 2.99 | 120 / 120 | 0.488 s | 0.517 s | 44 ms |
| **3.5** | 3.48 | 120 / 120 | 0.539 s | 0.560 s | 44 ms |
| 3.75 | 3.63 | 120 / 120 | 0.933 s | 1.380 s | 873 ms |
| 4.0 | 3.63 | 119 / 120 | 1.804 s | 3.185 s | 2,661 ms |

**Why.** The worker cannot serve more than about 3.63 requests/s of this workload. Above that, the extra requests only
wait: 7% more load, from 3.5 to 3.75, makes P95 latency 2.5 times longer. The wait shows up in TTFT.

**Does it hold?** At 3.5 requests/s, a run of 720 requests over 206 seconds had no failures and a P95 of 0.599 s. The P95 of each
quarter was 590, 606, 587 and 611 ms, so latency did not drift.

**A mistake worth keeping.** The first attempt at 4 requests/s completed only 88 of 120 requests. The other 32 were HTTP
429: the gateway's own rate limiter was being measured, not the GPU. The table uses a gateway with that limit raised.

Raw data: [`open-loop/`](../../benchmarks/tuning/open-loop).

## 4. CPU against GPU

| Work | CPU | GPU | Speedup |
|---|---:|---:|---:|
| Decode 128 tokens (three alternating rounds) | 3,114 ms | 1,594 ms | 1.95× |
| Prefill 268 tokens (one session each) | 1,680 ms | 356 ms | 4.7× |

**Why.** Prefill processes many tokens in parallel, which suits a GPU. Decode produces one token at a time and is usually
limited by how fast the weights can be read from memory, so the gap is smaller.

The command line of the CPU server was not saved, so its thread count is unknown.
Raw data: [`cpu-gpu/`](../../benchmarks/tuning/cpu-gpu); the GPU prefill is the P0 run below.

## 5. GPU clocks

The same test gave different results twelve minutes apart. The GPU state recorded during each run explains it:

| | P3 | P0 | Ratio |
|---|---:|---:|---:|
| Graphics clock (median under load) | 1,303 MHz | 1,708 MHz | 1.31× |
| Memory clock (median under load) | 2,504 MHz | 3,504 MHz | 1.40× |
| Prefill, 268 tokens | 475.2 ms | 356.1 ms | 1.33× faster |
| Decode, 8 tokens | 122.2 ms | 87.8 ms | 1.39× faster |

**Why.** Prefill sped up about as much as the graphics clock, and decode about as much as the memory clock. This fits
the usual picture of compute-bound prefill and memory-bound decode. It is a single pair of runs in which both clocks changed
together, so it is a clue and not proof.

The laptop was on AC power in the P0 run. The power source was not recorded in the P3 run; running on battery is the
likely cause. The later native comparisons record the power state.
Raw data: [`gpu-clocks/`](../../benchmarks/tuning/gpu-clocks).

## 6. Micro-batch size: a gain that did not survive

`--ubatch-size` limits how many prompt tokens go to the GPU in one step. The default is 512. Median prefill of three
alternating rounds, each against its own reference:

| Prompt tokens | 512 → 256 | 512 → 128 |
|---:|---:|---:|
| 108 | 135.7 → 136.8 ms (+0.8%) | 135.8 → 136.7 ms (+0.6%) |
| 268 | 358.2 → 309.1 ms (**−13.7%**) | 360.5 → 321.4 ms (**−10.9%**) |
| 780 | 845.9 → 854.9 ms (+1.1%) | 850.4 → 894.3 ms (+5.2%) |

At 268 tokens the gain repeated in every round. It was then tested through the gateway, with unique 338-token
prompts:

| Concurrency | Default, requests/s (three rounds) | `--ubatch-size 256` |
|---:|---:|---:|
| 2 | 1.73, 1.81, 1.82 | 1.66, 1.73, 1.76 |
| 4 | 1.52, 1.96, 1.99 | 1.58, 1.93, 1.94 |

**Decision.** Keep the default. The gain exists at one prompt length and disappears in the workload that matters. Why 268
tokens benefits was not established. The gateway test is also weak: 20 requests per run and answers of varying length.
Raw data: [`ubatch/`](../../benchmarks/tuning/ubatch).

## 7. Continuous batching: no difference here

| Run at concurrency 4 | Off | On |
|---|---:|---:|
| 40 requests | 3.59 requests/s | 3.77 requests/s |
| 40 requests, repeated | 3.78 | 3.96 |
| 120 requests | 3.91 | 3.83 |

**Why.** The short runs favour "on" and the longest one favours "off", so the difference is noise. A likely reason is the
workload: four clients, four slots and equal output lengths leave few gaps for continuous batching to fill. Mixed
lengths with more clients than slots would be the fair test, and it has not been run.
Raw data: [`continuous-batching/`](../../benchmarks/tuning/continuous-batching).

## 8. CPU threads: no difference when the GPU does the work

128-token decode, median of three runs:

| Concurrency | Baseline | `--threads 2` |
|---:|---:|---:|
| 1 | 80.6 tokens/s | 79.7 tokens/s |
| 2 | 120.1 | 116.7 |
| 4 | 149.6 (144.7–150.9) | 144.1 (143.1–152.5) |

**Why.** All layers were offloaded to the GPU, so extra CPU threads have little to do. The baseline's thread count was not
saved with that run; other servers on this machine used 4 at the time.
Raw data: [`threads/`](../../benchmarks/tuning/threads).

## Limits

- One laptop, one 0.5B model and short outputs. The ratios will differ on other hardware.
- Sections 1, 2, 3, 5 and 7 mostly have one run per setting. Sections 4 (decode), 6 and 8 have three.
- Server flags were not saved with every run. Where one matters and is missing, the section says so.
- The llama.cpp build was not recorded.

## Next

1. Test continuous batching with mixed output lengths and more clients than slots.
2. Repeat the KV context test with [quantised KV cache types](../../benchmarks/native/README.md) on the GPU.
3. Repeat on a larger GPU with a model that fills its memory.

To measure these again: [`benchmark.py`](../../scripts/benchmark.py) for load,
[`profile_prefill.py`](../../scripts/profile_prefill.py) for prefill and decode timings, and
[`profile_native_decode_fixed.py`](../../scripts/profile_native_decode_fixed.py) for fixed-length decode.
