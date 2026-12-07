# ARCSPOT AI Infrastructure — Sprint 02

## Changes

- Added `LlamaCppProvider`, an asynchronous adapter for the OpenAI-compatible llama.cpp API.
- Provider selection through `ARCSPOT_PROVIDER`: `mock` or `llama_cpp`.
- SSE streaming forwarded by the gateway.
- Non-streaming responses preserve llama.cpp-reported `usage` and `finish_reason`.
- Metrics separate reported tokens from streaming chunks.
- MockProvider remains available for tests without a model.

## Configuration

Copy `.env.example` to `.env` to keep the configuration documented. The project reads process environment variables; automatic `.env` loading requires installing and configuring `python-dotenv` in a later step. For this sprint, set variables in PowerShell.

## Run on Windows

Terminal 1 — llama.cpp:
```powershell
llama serve -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --device none --threads 4 --ctx-size 2048 --predict 128 --host 127.0.0.1 --port 9931 --metrics
```

Terminal 2 — gateway:
```powershell
cd Z:\\arcspot_ai_infrastructure
.\\.venv\\Scripts\\Activate.ps1
$env:ARCSPOT_PROVIDER = "llama_cpp"
$env:LLAMA_CPP_BASE_URL = "http://127.0.0.1:9931/v1"
$env:LLAMA_CPP_MODEL = "Qwen2.5-0.5B-Instruct"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Tests

```powershell
python -m pytest -v
```

Tests use MockProvider and do not require a running llama.cpp server.

## Gateway inference test

```powershell
$body = @{
    model = "arcspot-qwen"
    messages = @(
        @{ role = "user"; content = "Explain distributed LLM inference in three sentences." }
    )
    temperature = 0.2
    max_tokens = 100
} | ConvertTo-Json -Depth 6

$utf8 = [System.Text.Encoding]::UTF8.GetBytes($body)

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $utf8
```

## Streaming test

```powershell
$body = @{
    model = "arcspot-qwen"
    messages = @(
        @{ role = "user"; content = "Describe how an inference gateway works." }
    )
    stream = $true
    temperature = 0.2
    max_tokens = 80
} | ConvertTo-Json -Depth 6

$utf8 = [System.Text.Encoding]::UTF8.GetBytes($body)

Invoke-WebRequest `
    -Uri "http://127.0.0.1:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $utf8
```

## Metrics and interpretation

- `arcspot_generation_tokens_total`: tokens reported by the provider in non-streaming responses.
- `arcspot_stream_chunks_total`: content chunks received during streaming; these do not necessarily correspond to tokens.
- TTFT and inter-token latency will be measured in the next stage's streaming benchmark.

The project validates software integration with a local model. By itself, this does not demonstrate production experience with distributed clusters or GPUs.
