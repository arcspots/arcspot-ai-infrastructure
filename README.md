# ARCSPOT AI INFRASTRUCTURE

**An AI inference infrastructure laboratory focused on model serving, performance engineering, and scalable inference architecture.**

ARCSPOT AI Infrastructure is a Python-based inference gateway designed to provide a unified API for language model inference while measuring and controlling request execution.

The project currently integrates a real local LLM through `llama.cpp`, supports streaming and non-streaming completions, implements bounded admission control, and provides benchmarking and performance analysis tools.

The long-term direction is to evolve toward distributed AI inference and model serving across heterogeneous compute environments.

## Current Capabilities

- FastAPI inference gateway.
- OpenAI-compatible `/v1/chat/completions` endpoint.
- Provider abstraction independent of the inference engine.
- Real `llama.cpp` integration through HTTP.
- Local Qwen2.5-0.5B-Instruct GGUF model.
- Mock provider for automated testing.
- Streaming responses using Server-Sent Events (SSE).
- Non-streaming inference.
- Bounded request admission control.
- Configurable concurrency limits and waiting queue.
- Queue timeout and overload rejection.
- Prometheus metrics.
- Asynchronous inference benchmark.
- Benchmark comparison and performance analysis.
- Automated API and admission-control tests.
- Environment-based configuration using `.env`.

## Architecture

```text
                 Applications / Clients
                          |
                          v
                ARCSPOT Inference Gateway
                       FastAPI
                          |
             +------------+------------+
             |                         |
             v                         v
       Admission Control          Prometheus
       - Max concurrency          Metrics
       - Bounded queue
       - Queue timeout
       - Overload rejection
             |
             v
       InferenceProvider
          Interface
             |
       +-----+------+
       |            |
       v            v
   MockProvider  LlamaCppProvider
                      |
                      v
                llama.cpp Server
                      |
                      v
              Qwen2.5-0.5B-Instruct
                  GGUF / CPU
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| API framework | FastAPI |
| Data validation | Pydantic |
| HTTP client | HTTPX |
| Inference engine | llama.cpp |
| Model | Qwen2.5-0.5B-Instruct GGUF |
| Metrics | Prometheus Client |
| Configuration | python-dotenv |
| Testing | Pytest |
| Async testing | pytest-asyncio |

## Project Structure

```text
arcspot_ai_infrastructure/
|
+-- app/
|   +-- providers/
|   |   +-- base.py
|   |   +-- mock.py
|   |   +-- llama_cpp.py
|   |
|   +-- admission.py
|   +-- main.py
|   +-- schemas.py
|
+-- scripts/
|   +-- benchmark.py
|   +-- compare_benchmarks.py
|   +-- analyze_performance.py
|
+-- tests/
|   +-- conftest.py
|   +-- test_api.py
|   +-- test_admission.py
|   +-- test_admission_api.py
|
+-- reports/
|
+-- .env.example
+-- .gitignore
+-- requirements.txt
+-- README.md
```

## Requirements

- Python 3.11 or newer.
- Windows, Linux, or macOS.
- A running `llama.cpp` server for real model inference.
- A compatible GGUF model.

The MockProvider can be used without a GPU or model download.

## Windows Setup (PowerShell)

```powershell
cd arcspot_ai_infrastructure

py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt

Copy-Item .env.example .env
```

If PowerShell blocks virtual environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Configuration

The application loads environment variables from `.env` using `python-dotenv`.

Main configuration:

| Variable | Default | Description |
|---|---|---|
| `ARCSPOT_PROVIDER` | `llama_cpp` | Inference provider |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:9931/v1` | llama.cpp API address |
| `LLAMA_CPP_MODEL` | `Qwen2.5-0.5B-Instruct` | Model identifier |
| `LLAMA_CPP_TIMEOUT_SECONDS` | `180` | Provider timeout |
| `ARCSPOT_MOCK_TOKEN_DELAY_MS` | `35` | Mock response delay |
| `ARCSPOT_MOCK_TOKENS` | `24` | Mock response fragment count |
| `ARCSPOT_MAX_CONCURRENCY` | `2` | Maximum active inference requests |
| `ARCSPOT_MAX_QUEUE_SIZE` | `10` | Maximum waiting requests |
| `ARCSPOT_QUEUE_TIMEOUT_SECONDS` | `30` | Maximum queue waiting time |

Supported providers:

- `llama_cpp`: real inference through a running llama.cpp server.
- `mock`: synthetic responses for testing and development.

## Running the Application

### 1. Start the llama.cpp Server

Start the model server in a separate terminal:

```powershell
llama serve -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --device none --threads 4 --ctx-size 2048 --predict 128 --host 127.0.0.1 --port 9931 --metrics
```

This configuration uses CPU inference.

### 2. Start the ARCSPOT Gateway

In another terminal, activate the virtual environment and run:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

The gateway will be available at:

- API: `http://127.0.0.1:8001`
- Health: `http://127.0.0.1:8001/health`
- Metrics: `http://127.0.0.1:8001/metrics`
- API documentation: `http://127.0.0.1:8001/docs`

### 3. Verify the API

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
```

## Inference API

Endpoint:

`POST /v1/chat/completions`

Example non-streaming request:

```powershell
$body = @{
    model = "Qwen2.5-0.5B-Instruct"
    messages = @(
        @{
            role = "user"
            content = "Explain inference latency."
        }
    )
    stream = $false
    max_tokens = 64
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8001/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

The endpoint follows the OpenAI chat completion request/response structure for supported functionality. It is not a complete implementation of the OpenAI API.

### Streaming

Set `stream` to `true` to receive Server-Sent Events (SSE).

The gateway forwards generated content fragments and completion metadata when supported by the provider.

## Admission Control

The gateway uses a bounded admission controller to regulate concurrent inference execution.

Example configuration:

```dotenv
ARCSPOT_MAX_CONCURRENCY=2
ARCSPOT_MAX_QUEUE_SIZE=10
ARCSPOT_QUEUE_TIMEOUT_SECONDS=30
```

Behavior:

- Requests acquire an execution slot when capacity is available.
- Additional requests wait in a bounded queue.
- Requests are rejected when the queue is full.
- Requests exceeding the queue timeout receive HTTP `503`.
- Streaming requests retain their admission slot until the response finishes.

This protects the inference backend from uncontrolled concurrent workload execution.

Queue admission controls concurrency. It is different from request-rate limiting.

## Prometheus Metrics

The gateway exposes metrics through:

`GET /metrics`

Current metrics include:

- `arcspot_http_requests_total`
- `arcspot_http_request_duration_seconds`
- `arcspot_time_to_first_chunk_seconds`
- `arcspot_stream_chunk_interarrival_seconds`
- `arcspot_generation_duration_seconds`
- `arcspot_generation_tokens_total`
- `arcspot_stream_chunks_total`
- `arcspot_generation_tokens_per_second`
- `arcspot_inference_active_requests`
- `arcspot_inference_waiting_requests`
- `arcspot_inference_queue_rejected_total`
- `arcspot_inference_queue_timeouts_total`
- `arcspot_inference_queue_wait_seconds`

**Measurement note:** streamed content fragments are not necessarily equivalent to model tokens. Actual token throughput depends on usage metadata being available from the inference provider.

## Benchmarking

The benchmark tool performs asynchronous requests against the gateway and generates JSON reports.

Run:

```powershell
python scripts/benchmark.py
```

Default configuration:

| Parameter | Default |
|---|---|
| Gateway URL | `http://127.0.0.1:8001` |
| Requests | 6 |
| Concurrency | 1 |
| Warmup | 1 |
| Maximum tokens | 64 |
| Timeout | 180 seconds |
| Engine | `llama.cpp` |
| Model | `Qwen2.5-0.5B-Instruct` |
| Output directory | `reports` |

Example:

```powershell
python scripts/benchmark.py `
    --url http://127.0.0.1:8001 `
    --requests 50 `
    --concurrency 2 `
    --warmup 1 `
    --max-tokens 64 `
    --timeout 180 `
    --engine llama.cpp `
    --model Qwen2.5-0.5B-Instruct `
    --output-dir reports
```

Available measurements include:

- Request latency.
- P50, P95, and P99 latency.
- Time to first token/content.
- Generation duration.
- Stream chunk inter-arrival time.
- Request throughput.
- Completion token throughput when usage metadata is available.
- Success and error rates.
- Individual request results.

## Benchmark Comparison

Compare multiple benchmark reports:

```powershell
python scripts/compare_benchmarks.py
```

Available arguments:

- `--pattern`: selects report files to compare.
- `--output`: defines the consolidated report path.

Inspect all arguments:

```powershell
python scripts/compare_benchmarks.py --help
```

## Performance Analysis

Analyze a consolidated benchmark report:

```powershell
python scripts/analyze_performance.py
```

Or specify input and output files:

```powershell
python scripts/analyze_performance.py `
    --input reports/benchmark_comparison.json `
    --output reports/performance_analysis.json
```

The analysis includes:

- Throughput scaling.
- Latency impact under increased concurrency.
- Incremental throughput gains.
- Scaling efficiency.
- Performance warnings and recommendations.

## Running Tests

Automated tests use MockProvider to isolate API and admission-control behavior from the local model server.

The test configuration is defined in `tests/conftest.py`.

Run the complete test suite:

```powershell
python -m pytest -v
```

Current automated coverage includes:

- Health endpoint.
- Non-streaming completion.
- Streaming completion.
- Prometheus metrics endpoint.
- Provider selection.
- Unknown provider rejection.
- Admission slot acquisition and release.
- Queue behavior and rejection.
- Queue timeout.
- Request cancellation cleanup.
- Streaming admission lifecycle.

## Current Implementation Status

### Implemented

- FastAPI inference gateway.
- Provider abstraction.
- Mock inference provider.
- Real llama.cpp integration.
- Local GGUF model inference.
- Streaming and non-streaming completion.
- Bounded admission control.
- Prometheus instrumentation.
- Benchmark execution.
- Benchmark comparison.
- Performance analysis.
- Automated tests.
- Environment-based configuration.

### Planned Engineering Directions

- Request rate limiting.
- Timeout and retry policies.
- Circuit breaker.
- Multi-engine inference routing.
- Load balancing across inference workers.
- vLLM and SGLang integration.
- GPU-aware scheduling.
- Distributed inference.
- KV cache transfer and disaggregated prefill/decode.
- NIXL and Mooncake integration.
- Distributed observability.
- Containerized deployment and orchestration.

These are planned engineering directions and are not represented as completed capabilities.

## Current Limitations

- The current deployment uses a single local inference server.
- The current real model workload runs on CPU.
- Distributed inference workers are not implemented yet.
- KV cache transfer is not implemented yet.
- Production-grade authentication and rate limiting are not implemented yet.
- Kubernetes and multi-node deployment are not currently provided.

The current implementation is a functional local inference gateway and performance engineering laboratory, not yet a production distributed inference platform.

## Engineering Focus

ARCSPOT AI Infrastructure explores practical engineering challenges in AI systems:

- Inference request lifecycle management.
- Backend abstraction.
- Asynchronous execution.
- Streaming response handling.
- Workload admission and backpressure.
- Latency and throughput measurement.
- Performance behavior under concurrency.
- Observability and operational metrics.

The objective is to progressively evolve the system toward scalable and distributed AI inference infrastructure.