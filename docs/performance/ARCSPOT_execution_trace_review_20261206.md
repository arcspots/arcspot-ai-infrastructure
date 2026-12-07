# ARCSPOT execution profile — December 6, 2026

## Outcome

The native C1/C4 workload completed successfully. The ETL covers both phases and was read locally. The GPU sensor CSV lost its tail: there are no complete samples within the measured C4 window. This CSV cannot support a C1/C4 sensor comparison.

## Provenance and conditions

- Source: `trace-20261206-143218.zip`.
- Backend: PID 2676; `llama.exe serve`, Vulkan0, 99 GPU layers requested, two CPU threads, configured context 2048, port 9931.
- Native `/completion` endpoint; non-streaming; temperature zero; seed 42; prompt caching enabled; fixed output of 128 tokens with `ignore_eos=true`.
- C1 and C4: 12 measured requests per case; two warmup requests per slot.
- WPR: `GeneralProfile` and `GPU`, file mode. This instrumented run helps locate activity; it does not replace reference runs without WPR.

## Validation

- Two completed cases, 24 measured responses and ten warmup responses.
- All 34 responses generated 128 tokens, stopped at the limit and did not truncate input.
- Measured output totaled 3072 tokens; native deltas confirm 1536 per case.
- ETL: 435159040 bytes (415 MiB), 415 buffers, UTC interval 17:32:20.004614 to 17:33:11.474890.
- ETL header: `EventsLost=0`, `BufferLost=0`.
- Traversed 6046285 event records, including 434958 events from the DxgKrnl graphics provider. The header pass found no invalid buffers. Selected CPU payloads decoded without errors. The presence of graphics events does not constitute a complete semantic analysis of queues or kernels.

## Instrumented benchmark

| Concurrency | Batch throughput | Client latency P50 | Native generation P50 |
|---|---:|---:|---:|
| C1 | 79.71 tokens/s | 1.603 s | 1.574 s |
| C4 | 153.04 tokens/s | 3.344 s | 3.289 s |

Each case has only one repetition of 12 requests. Higher throughput at higher concurrency still comes with higher individual latency.

## Process CPU in the ETL

Running time was estimated from context-switch events: intervals between thread switch-in and switch-out, clipped to the measured windows. Only threads mapped to PID 2676 were included.

| Concurrency | Measured window | Summed CPU time | Equivalent logical processors | Share of an eight-logical-processor host |
|---|---:|---:|---:|---:|
| C1 | 19.270 s | 19.841 s | 1.030 | 12.87% |
| C4 | 10.037 s | 10.597 s | 1.056 | 13.20% |

Most CPU time is concentrated in threads 5976 and 11072. Approximately 88.2% of process CPU samples in C1 and 90.2% in C4 point to instructions in the `llama.exe` module.

This locates activity in the native backend. It does not identify the exact function or, by itself, distinguish useful computation, preparation and busy waiting. Function names were not resolved; these samples must not be attributed to a specific operation.

## GPU sensors: measured C1 window

Nineteen complete rows were correlated using a local offset of three hours behind UTC, consistent with the session's recorded times.

| Metric | Result |
|---|---:|
| Mean GPU utilization | 91.21% |
| Minimum/maximum utilization | 73% / 94% |
| GPU memory used | 753–756 MiB of 4096 MiB |
| Temperature | 67–73 °C |
| Graphics clock | 1683–1708 MHz |
| Memory clock | 3504 MHz |
| Performance state | P0 |

Sensors describe the entire device, not just this PID. High utilization does not reveal multiprocessor occupancy or distinguish compute limits from bandwidth limits. Memory controller utilization is neither the percentage of occupied VRAM nor a direct measurement of maximum bandwidth.

VRAM usage did not approach capacity during this window. Temperature alone neither proves nor rules out thermal or power throttling.

## CSV failure and correction

The CSV contains 36 complete rows and one incomplete final row. Its last complete row is at 14:32:54.386 local time (17:32:54.386 UTC). The measured C4 window started at 14:32:56.016 local time. Consequently, earlier C4 readings belong to warmup and must not be used as sensors for the measured phase.

The previous routine forcibly stopped the continuous `nvidia-smi` process. The missing tail is consistent with output still buffered at termination. This is a collection routine failure, not an inference request failure.

The new `profile_decode_gpu_capture.py` collector issues finite queries, writes and flushes each complete CSV row, includes collector UTC timestamps, records failures and waits for the sampling thread to finish. It repeats only the short workload and sensors; it does not start another WPR recording.

## Decisions

1. Preserve the ETL and native results from this run.
2. Do not interpret missing C4 sensors as idleness or zero utilization.
3. Complete C1/C4 sensor collection with the corrected collector before comparing clocks and utilization across concurrency levels.
4. The physical bottleneck remains undetermined. Symbol resolution and interpretation of graphics execution/scheduling events require further work; this report does not claim to have identified a limiting kernel.
