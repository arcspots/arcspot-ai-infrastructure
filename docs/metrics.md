# ARCSPOT AI Infrastructure — metrics update

This package contains replacements for:

- `app/main.py`
- `app/providers/llama_cpp.py`

## Installation

Back up both existing files and replace them with the files in this package, preserving the directory structure.

## New metrics

- `arcspot_time_to_first_chunk_seconds`: time to the first content chunk.
- `arcspot_stream_chunk_interarrival_seconds`: interval between consecutive chunks; this does not represent inter-token latency.
- `arcspot_generation_duration_seconds`: duration from the first chunk to stream completion, or generation timing reported by llama.cpp for non-streaming calls.
- `arcspot_generation_tokens_per_second`: provider-reported tokens divided by generation duration, when both are available.
- `arcspot_generation_tokens_total`: completion tokens reported by the provider. Synthetic MockProvider usage is excluded.

Existing metrics for requests, total duration, reported tokens and chunks remain available.

## Streaming usage metadata

Support for `stream_options: {"include_usage": true}` depends on the OpenAI-compatible server version or build. It is disabled by default for compatibility. After confirming that your `llama.cpp` accepts this option and returns `usage` in the final event, enable it in the same PowerShell session:

```powershell
$env:LLAMA_CPP_STREAM_INCLUDE_USAGE = "true"
```

Without this metadata, the system measures TTFT, chunk intervals and stream duration, but does not invent token counts or tokens/s for streaming.

## Run

With the virtual environment activated:

```powershell
$env:ARCSPOT_PROVIDER = "llama_cpp"
$env:LLAMA_CPP_BASE_URL = "http://127.0.0.1:9931/v1"
$env:LLAMA_CPP_MODEL = "Qwen2.5-0.5B-Instruct"
python -m pytest -v
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/metrics` after chat requests.

## Interpretation notes

- The chunk inter-arrival histogram measures SSE text chunks, not individual tokens.
- Gateway TTFT is measured from the start of request handling to the first non-empty chunk.
- A streaming error after the response starts cannot change the HTTP status already sent. The metric therefore uses `status="stream_error"` for this case.
- Streaming `arcspot_generation_duration_seconds` starts at the first chunk; it excludes prefill time before that chunk.
- Non-streaming duration uses `timings.predicted_ms` when provided by the server. Total HTTP duration is not treated as pure generation time.
