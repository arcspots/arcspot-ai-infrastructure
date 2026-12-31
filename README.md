<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arcspot-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arcspot-banner-light.svg">
  <img src="docs/assets/arcspot-banner-light.svg" alt="ARCSPOT AI Infrastructure: the reliability layer between your application and your model server" width="100%">
</picture>

<br/>

An OpenAI-compatible inference gateway with admission control, token-aware and health-aware routing,
circuit breaking, worker lifecycle management and built-in observability.
Written in asynchronous Python and designed around failure.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-412991?logo=openai&logoColor=white)
![llama.cpp](https://img.shields.io/badge/backend-llama.cpp-0f172a)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/dashboards-Grafana-F46800?logo=grafana&logoColor=white)
[![Tests](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/ci.yml/badge.svg)](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/ci.yml)
[![Kubernetes](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/kubernetes.yml/badge.svg)](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/kubernetes.yml)
[![Native benchmark](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/native-benchmark.yml/badge.svg)](https://github.com/arcspots/arcspot-ai-infrastructure/actions/workflows/native-benchmark.yml)
![Status](https://img.shields.io/badge/status-active%20development-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Architecture](#4-architecture) ·
[Failure behaviour](#5-request-lifecycle-and-failure-behaviour) ·
[Security](#7-security-model) ·
[Quickstart](#12-quickstart) ·
[Validation](#13-validation-and-performance) ·
[Limitations](#18-known-limitations) ·
[Roadmap](#19-roadmap)

📖 **Engineering write-up:** [When an inference worker disappears](https://arcspots.github.io/arcspot-ai-infrastructure/)

</div>

> [!NOTE]
> **Project status.** ARCSPOT has been validated with two real `llama.cpp` workers on one Windows host.
> The gateway routed around an unavailable worker, retried an interrupted non-streaming request, and
> reported an interrupted stream to the client without replaying it. CI also deploys two gateways and Redis to a
> single-node Kubernetes cluster, with the mock provider. It is **not** a managed production service: several
> gateways can share client limits and worker capacity, but not health or registrations, and cross-host operation
> has not been validated.
> See [results](#13-validation-and-performance), [limitations](#18-known-limitations) and the [roadmap](#19-roadmap).

### At a glance

| | Result | Context |
|---|---:|---|
| Two-worker reliability run | **100 / 100** requests | distribution → isolation → recovery, 6,400 completion tokens |
| Unhealthy detection | **7.18 s** | from worker stop to first unhealthy report (includes polling interval) |
| Recovery | **3.63 s** | from relaunch to first routable report |
| Single-worker gateway runs | **900 / 900** requests | 3 concurrency levels × 3 repetitions × 100 requests |
| Mid-request non-streaming fault | **HTTP 200** | one client POST, two worker attempts, transparent retry |
| Mid-stream fault | **SSE error + `[DONE]`** | partial output never replayed, capacity fully released |
| In-process llama.cpp vs gateway | **40.6 → 37.1** tokens/s | one client on a noisy CPU-only cloud VM; includes HTTP and `llama-server`, not only the gateway |
| Kubernetes rolling restart | **0 failed** requests | both gateways replaced under load with the mock provider; checked in CI on kind |
| Regression suite | **1,638 tests** | revision `a88dcda`; CI on Ubuntu and Windows × Python 3.11 / 3.12 / 3.13 |

The raw data behind the measurements is in [`benchmarks/`](benchmarks/README.md), and CI recomputes the numbers from it.

Companion project: [ARCSPOT LLM Profiler](https://github.com/arcspots/arcspot-llm-profiler), a C++17 tool that shows
what limits `llama.cpp` on one machine and tests whether a change made it faster.

### In one minute

| ARCSPOT **is** | ARCSPOT **is not** |
|---|---|
| A gateway that sits in front of one or more model servers and decides *whether*, *where* and *how safely* a request runs | An inference engine. Tokens are produced by `llama.cpp` (or Ollama); ARCSPOT never touches model weights |
| A study of failure semantics: overload, worker loss, mid-stream interruption, cancellation, stale events | A replacement for LiteLLM, vLLM's router or a managed AI gateway |
| A single-process system that can share client limits and worker capacity with other gateways through Redis | A distributed control plane (yet). Health, circuit breakers and registrations live in one process |
| Small, independently tested components with ADRs | A single proxy function |

---

## Contents

**Part I · Overview**
1. [Why this exists](#1-why-this-exists)
2. [Highlights](#2-highlights)
3. [Core concepts](#3-core-concepts)

**Part II · Design**

4. [Architecture](#4-architecture)
5. [Request lifecycle and failure behaviour](#5-request-lifecycle-and-failure-behaviour)
6. [Design deep dives](#6-design-deep-dives)
7. [Security model](#7-security-model)

**Part III · Operating ARCSPOT**

8. [Observability](#8-observability)
9. [API reference](#9-api-reference)
10. [Streaming client contract](#10-streaming-client-contract)
11. [Configuration](#11-configuration)
12. [Quickstart](#12-quickstart)

**Part IV · Evidence**

13. [Validation and performance](#13-validation-and-performance)
14. [Testing and CI](#14-testing-and-ci)
15. [Engineering decisions](#15-engineering-decisions)

**Part V · Reference**

16. [Project structure](#16-project-structure)
17. [Documentation map](#17-documentation-map)
18. [Known limitations](#18-known-limitations)
19. [Roadmap](#19-roadmap)

---

# Part I · Overview

## 1. Why this exists

Starting a model server is the easy part. Running it as a **service** raises a different set of
questions, and the inference engine answers none of them:

| Question | How ARCSPOT answers it |
|---|---|
| What happens when 200 requests arrive and the backend can serve 4? | **Admission control**: bounded concurrency, a bounded FIFO queue, a queue timeout and explicit `503` rejection with `Retry-After`. |
| Which worker should take this request? | **Health-aware routing** over healthy workers with free capacity, ranked by latency, load and failure history. |
| Will this prompt even fit on that worker? | **Token-aware admission per worker**: prompt tokens are counted with the engine's own tokenizer and reserved together with `max_tokens`. |
| What if a worker fails halfway through a request? | The request retries on another worker as long as the client has received no content. After that, a stream reports an SSE error without replaying partial output. |
| How do we stop hammering a worker that keeps failing? | A per-worker **circuit breaker** with a single recovery probe. |
| How do workers join and leave without corrupting state? | **Leases, generations and shielded rollback** for registration, draining and shutdown. |
| What happens when a client disconnects mid-generation? | The attempt is recorded as `cancelled`, **not** as a worker failure, and every reservation is released. |
| Who may send requests, and how much? | Optional **API keys**, each with its own request rate and daily token limit. |
| Who may add a backend at runtime? | A **fail-closed admin plane**: bearer token, exact endpoint allowlist, private-network IPv4 only. |
| How do we know what is going on? | Prometheus metrics, per-request timing breakdowns, a Grafana dashboard and 12 alert rules. |

## 2. Highlights

<table>
<tr>
<td width="50%" valign="top">

**🔌 OpenAI-compatible API**<br/>
`/v1/chat/completions` (JSON and SSE streaming) and `/v1/models`. Verified with the official `openai` Python SDK.

</td>
<td width="50%" valign="top">

**🧯 Failure-first design**<br/>
Cancellation, partial registration, stale events and shutdown races are handled explicitly and covered by regression tests.

</td>
</tr>
<tr>
<td valign="top">

**🧮 Token-aware routing**<br/>
Optional per-worker token budgets. Prompts are measured with the backend's native chat template and tokenizer, then checked against context limits and remaining budget.

</td>
<td valign="top">

**⚖️ Multi-worker pools**<br/>
Several workers serve the same public model alias, each with its own capacity, token budget, health monitor and circuit breaker.

</td>
</tr>
<tr>
<td valign="top">

**🧩 Pluggable providers**<br/>
One interface (`generate`, `complete`, `count_prompt_tokens`, `health_check`, `aclose`) with `mock`, `llama.cpp` and `Ollama` implementations.

</td>
<td valign="top">

**🔐 Fail-closed control plane**<br/>
Runtime worker registration and draining behind a constant-time bearer check and an exact, private-network endpoint allowlist.

</td>
</tr>
<tr>
<td valign="top">

**📈 Observable by default**<br/>
Prometheus metrics for every stage, per-request timing diagnostics, a provisioned Grafana dashboard and 12 alert rules.

</td>
<td valign="top">

**🧪 Evidence, not claims**<br/>
More than 1,500 regression tests, fault-injection experiments with [published raw data](benchmarks/README.md), and an offline checker for client-visible SSE traces.

</td>
</tr>
<tr>
<td valign="top">

**🔑 API keys and shared limits**<br/>
Optional keys, each with its own request rate and daily token limit. Several gateways can share these limits, and the capacity of the workers they have in common, through Redis and keep serving when it fails.

</td>
<td valign="top">

**📦 Ready to deploy and measure**<br/>
[Docker Compose](#run-the-whole-stack-with-docker-compose) and [Kubernetes](#run-it-on-kubernetes) setups that need no model, and a [C++17 benchmark](benchmarks/native/README.md) that links llama.cpp directly.

</td>
</tr>
</table>

## 3. Core concepts

The rest of this document uses these terms precisely.

| Term | Meaning |
|---|---|
| **Model alias** | The public name a client sends in `model`, for example `arcspot-chat`. One alias can map to many deployments. |
| **Deployment** | One worker serving one alias, with declared **capabilities** (`streaming`, `max_context_tokens`, `max_output_tokens`, `tool_calling`). |
| **Worker** | A managed backend: provider client, capacity, optional token budget, health monitor, circuit breaker and performance tracker. |
| **Lease** | An explicit, owned reservation of shared capacity: an admission slot, a worker slot or a token reservation. Released exactly once. |
| **Permit** | A circuit-breaker ticket for one execution attempt. It ends as `success`, `failure` or `abandon`. |
| **Generation** | A version stamp on breaker state or on a worker registration. Late events from an older generation are ignored. |
| **Discovery lease** | A time-limited registration of a dynamic worker (TTL default 30 s). An expired lease leads to removal by the reconciler. |
| **Draining** | A worker that accepts no new requests while in-flight requests finish, before it is revoked. |

---

# Part II · Design

## 4. Architecture

ARCSPOT is organised in three planes that share one process:

| Plane | Responsibility | Main modules |
|---|---|---|
| **Data plane** | Accept, admit, route and execute inference requests; stream results | `main.py`, `api_keys.py`, `chat/`, `rate_limit.py`, `token_quota.py`, `coordination.py`, `admission.py`, `model_registry.py`, `orchestration.py`, `token_budget.py`, `providers/` |
| **Control plane** | Register, validate, drain, revoke and reconcile workers | `admin/`, `worker_manager.py`, `worker_runtime.py`, `worker_discovery.py`, `dynamic_worker_registrar.py`, `worker_discovery_monitor.py` |
| **Observability plane** | Measure every stage and expose it | Prometheus metrics in each module, `resource_monitoring/`, `observability/` |

The system view below shows every component in the single gateway process and how it reaches the workers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arcspot-architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arcspot-architecture-light.svg">
  <img src="docs/assets/arcspot-architecture-light.svg" alt="ARCSPOT system architecture: clients, the gateway pipeline, the worker pool with per-worker circuit breakers and health monitors, inference backends, the control plane and the observability stack" width="100%">
</picture>

The next diagram follows a single request through the data plane and shows where each rejection happens.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "fontSize": "14px", "lineColor": "#64748b", "primaryColor": "#e0f2fe", "primaryTextColor": "#0f172a", "primaryBorderColor": "#0284c7", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    client(["👤 Client<br/>OpenAI SDK · curl"])

    subgraph GW["API Gateway · FastAPI"]
        direction TB
        reg["① Model registry<br/>alias → deployments"]
        rl["② Client limits<br/>request rate · daily tokens"]
        adm["③ Admission control<br/>slots + bounded queue"]
        orch["④ Orchestrator<br/>health + token-aware lease"]
        reg --> rl --> adm --> orch
    end

    subgraph POOL["Worker pool · alias arcspot-chat"]
        direction TB
        subgraph WA["worker llama-a"]
            cbA{{"circuit breaker"}} --> pA["llama.cpp provider"]
        end
        subgraph WB["worker llama-b"]
            cbB{{"circuit breaker"}} --> pB["llama.cpp provider"]
        end
    end

    srvA[("llama-server<br/>:9931")]
    srvB[("llama-server<br/>:9932")]

    client ==> reg
    orch ==>|lease| cbA
    orch -.->|failover| cbB
    pA ==> srvA
    pB ==> srvB

    reg -. missing or unknown API key .-> e401["401"]
    reg -. unknown alias .-> e404["404"]
    reg -. no capable deployment .-> e503a["503 · Retry-After 1"]
    rl -. limit reached .-> e429["429 · Retry-After"]
    adm -. queue full / wait timeout .-> e503b["503 · Retry-After 1"]
    orch -. no healthy free slot .-> e503c["503 · Retry-After"]

    classDef stage fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e,stroke-width:1.5px
    classDef breaker fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef provider fill:#f5f3ff,stroke:#8b5cf6,color:#3b0764
    classDef backend fill:#0f172a,stroke:#334155,color:#e2e8f0
    classDef reject fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-dasharray:4 3
    classDef actor fill:#f1f5f9,stroke:#475569,color:#0f172a
    class reg,rl,adm,orch stage
    class cbA,cbB breaker
    class pA,pB provider
    class srvA,srvB backend
    class e401,e404,e503a,e429,e503b,e503c reject
    class client actor
```

Workers can also join and leave at runtime through lease-based discovery:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    admin(["🔐 Admin API<br/>POST / DELETE /admin/workers<br/>POST …/heartbeat"])
    pol{{"endpoint policy<br/>allowlist · private IPv4"}}
    disc["Worker discovery<br/>lease · generation · TTL"]
    regr["Dynamic registrar<br/>validate · register · rollback"]
    wm["Worker manager<br/>register · drain · shutdown"]
    mr["Model registry<br/>deployments"]
    rec(["⏱ Reconciler<br/>every 5 s"])

    admin --> pol --> regr
    regr <-->|lease + generation| disc
    regr --> wm
    regr --> mr
    rec -. expired leases .-> disc
    rec -. orphan recovery · retried revocations .-> regr

    classDef ctl fill:#f1f5f9,stroke:#475569,color:#0f172a
    classDef key fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef guard fill:#fef9c3,stroke:#ca8a04,color:#422006
    class disc,wm,mr,admin,rec ctl
    class regr key
    class pol guard
```

### Component map

| Layer | Component | Module | Responsibility |
|---|---|---|---|
| **Edge** | API gateway | [`app/main.py`](app/main.py) | Routes, HTTP translation, application lifecycle |
| | Chat pipeline | [`app/chat/`](app/chat) | Request preparation, failover, non-streaming and SSE execution, inference metrics |
| | API keys | [`app/api_keys.py`](app/api_keys.py) | Optional client authentication, strict key configuration |
| | Rate limiting | [`app/rate_limit.py`](app/rate_limit.py) | Token bucket per client, LRU-bounded client table |
| | Token quota | [`app/token_quota.py`](app/token_quota.py) | Daily token accounting and limit per API key |
| | Coordination | [`app/coordination.py`](app/coordination.py) | Optional: client limits and worker capacity shared by several gateways through Redis |
| | Admission control | [`app/admission.py`](app/admission.py) | Concurrency limit, bounded FIFO queue, explicit leases |
| **Routing** | Model registry | [`app/model_registry.py`](app/model_registry.py) | Model alias to deployments, capability matching |
| | Orchestrator | [`app/orchestration.py`](app/orchestration.py) | Worker selection, capacity tracking, token demand, worker leases |
| | Token budget | [`app/token_budget.py`](app/token_budget.py) | Per-worker token reservations with invariant checks |
| **Worker** | Worker runtime | [`app/worker_runtime.py`](app/worker_runtime.py) | Per-worker lifecycle state machine |
| | Health monitor | [`app/worker_health.py`](app/worker_health.py) | Periodic provider health checks |
| | Circuit breaker | [`app/circuit_breaker.py`](app/circuit_breaker.py) | `CLOSED` / `OPEN` / `HALF_OPEN` with generation-stamped permits |
| | Performance tracker | [`app/worker_performance.py`](app/worker_performance.py) | EWMA latency, success and failure counters, windowed failure rate |
| | Providers | [`app/providers/`](app/providers) | `mock`, `llama_cpp`, `ollama` behind one interface |
| **Control plane** | Admin API | [`app/admin/`](app/admin) | Authentication, endpoint policy, registration, heartbeat and removal routes |
| | Worker manager | [`app/worker_manager.py`](app/worker_manager.py) | Registration, draining, removal, safe shutdown |
| | Discovery | [`app/worker_discovery.py`](app/worker_discovery.py) | Lease-based registration with generations |
| | Registrar | [`app/dynamic_worker_registrar.py`](app/dynamic_worker_registrar.py) | Discovered worker to managed worker, with rollback |
| | Reconciler | [`app/worker_discovery_monitor.py`](app/worker_discovery_monitor.py) | Expired-lease cleanup, orphan recovery, revocation retries |
| | Config validation | [`app/worker_config.py`](app/worker_config.py) | Strict `ARCSPOT_WORKERS_JSON` validation |
| **Ops** | Resource monitoring | [`app/resource_monitoring/`](app/resource_monitoring) | CPU, memory and process sampling |

## 5. Request lifecycle and failure behaviour

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "activationBkgColor": "#e0f2fe", "labelBoxBkgColor": "#e0f2fe", "labelBoxBorderColor": "#0284c7", "labelTextColor": "#0c4a6e", "loopTextColor": "#0c4a6e"}}}%%
sequenceDiagram
    autonumber
    actor C as Client
    box rgba(14,165,233,0.08) Gateway process
        participant G as Gateway
        participant A as Admission
        participant O as Orchestrator
        participant B as Circuit breaker
    end
    box rgba(139,92,246,0.08) Worker
        participant P as Provider
    end

    C->>G: POST /v1/chat/completions

    rect rgba(148,163,184,0.15)
        Note over G: Phase 1 · cheap checks, nothing reserved
        G->>G: check API key, if keys are configured
        G->>G: resolve model alias and capabilities
        G->>G: request rate and daily token limits
    end

    rect rgba(14,165,233,0.10)
        Note over G,A: Phase 2 · admission
        G->>A: acquire admission lease
        alt queue full or wait timed out
            A-->>G: rejected
            G-->>C: 503 + Retry-After
        else admitted
            A-->>G: admission lease
        end
    end

    rect rgba(139,92,246,0.10)
        Note over G,B: Phase 3 · routing (bounded attempt budget)
        loop until a worker accepts
            G->>O: acquire(model, exclude = failed workers)
            O-->>G: worker lease (healthy, free slot, token budget)
            G->>B: acquire permit
            B-->>G: permit, or CircuitOpen and the worker is skipped
        end
    end

    rect rgba(16,185,129,0.10)
        Note over G,P: Phase 4 · execution
        G->>P: complete() / generate()
        alt success
            P-->>G: result or chunks
            G->>B: permit.success()
        else provider error, no content sent yet
            G->>B: permit.failure()
            G->>O: release lease and exclude worker
            Note over G,O: retry on the next eligible worker<br/>none left: 502, or SSE error + [DONE] if streaming
        else provider error after streamed content
            G->>B: permit.failure()
            G-->>C: SSE error event, then [DONE] (no replay)
        else client disconnects
            G->>B: permit.abandon()
            Note over G: outcome is cancelled, not a worker failure
        end
    end

    G->>A: release admission lease (shielded, idempotent)
    G-->>C: 200 + X-Request-ID
```

The order is deliberate: everything cheap and rejectable (API key, model lookup, client limits, admission)
happens before anything that reserves scarce capacity.

### Stage by stage

| # | Stage | What is checked | Reserved on success | Diagnostic field |
|---|---|---|---|---|
| 0 | Authentication | API key, when keys are configured | nothing | — |
| 1 | Model resolution | Alias exists; at least one deployment declares the needed capabilities | nothing | — |
| 2 | Client limits | Client bucket has a token; the API key has daily tokens left | one bucket token, a daily token reservation | — |
| 3 | Admission | Free global slot, or room in the FIFO queue before the timeout | admission lease | `admission_wait_ms` |
| 4 | Routing | Eligible worker, free slot, token budget, closed (or probing) circuit | worker lease, token reservation, breaker permit | `routing_ms` |
| 5 | Execution | Provider call; first chunk for streams | — | `ttft_ms`, `generation_ms`, `inference_ms` |
| 6 | Finalisation | Outcome recorded once; all reservations released in reverse order | — | `total_ms`, `outcome` |

Routing is bounded: a request gets at most `max(8, number_of_workers + 4)` routing attempts before it is
rejected, so a pool that keeps changing underneath a request cannot loop it forever.

### Failure matrix

| | Condition | Behaviour | Response |
|---|---|---|---|
| 🟥 | API keys configured, and the key is missing or unknown | Rejected before the model is looked up | `401` + `WWW-Authenticate: Bearer` |
| 🟥 | Unknown model alias | Rejected before any capacity is reserved | `404` |
| 🟥 | No deployment declares the requested capabilities | Rejected | `503` + `Retry-After: 1` |
| 🟧 | Client exceeded its rate limit | Rejected | `429` + `Retry-After` (seconds until a token, rounded up, min 1) |
| 🟧 | API key has too few daily tokens left | Rejected | `429` + `Retry-After` (seconds until 00:00 UTC, or 1 while tokens are only held by requests in flight) |
| 🟧 | Admission queue full, or queue wait timed out | Rejected explicitly | `503` + `Retry-After: 1` |
| 🟧 | No healthy worker has a free slot or enough token budget | Not queued; rejected | `503` + `Retry-After` (shortest open-circuit recovery, or 1) |
| 🟩 | Worker's circuit is open | Worker skipped, next candidate tried | transparent to the client |
| 🟩 | Provider error, **non-streaming** | Failure counted, worker excluded, request retried on another worker | `502` only when no other worker is left |
| 🟩 | Provider error, **streaming, before any content** | Same retry as above; the client only sees the answer from the next worker | `200`; if no other worker is left, the SSE error event below without content |
| 🟨 | Provider error, **streaming, after content** | Headers are already sent, so the error is emitted as an SSE event followed by `[DONE]`; no failover | `200` + `data: {"error": {"type": "inference_provider_error", ...}}` |
| ⬜ | Client disconnects or the request is cancelled | Recorded as `cancelled`; the breaker permit is **abandoned**, not failed; all leases released | n/a |
| 🟩 | Worker removed or re-registered while the request waited | Deployment is revalidated after the worker lease is granted | transparent to the client |

<sub>🟥 rejected before reservation · 🟧 rejected for capacity · 🟩 absorbed by the gateway · 🟨 surfaced in-band to the client · ⬜ cancelled</sub>

Successful responses carry an `X-Request-ID` header, and the same identifier appears in the completion
`id` (`chatcmpl-<request id>`).

## 6. Design deep dives

### 6.1 Admission control

[`app/admission.py`](app/admission.py) protects the execution layer before it is overloaded.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    req(["request"]) --> q1{"free slot<br/>and queue empty?"}
    q1 -- yes --> run["▶ execute"]
    q1 -- no --> q2{"queue below<br/>MAX_QUEUE_SIZE?"}
    q2 -- no --> rej["503 · Retry-After 1"]
    q2 -- yes --> wait["⏳ wait in FIFO order"]
    wait -- slot freed --> run
    wait -- QUEUE_TIMEOUT elapsed --> rej
    run --> rel["release lease<br/>shielded · idempotent"]

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef warn fill:#fef9c3,stroke:#ca8a04,color:#422006
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef neutral fill:#f1f5f9,stroke:#475569,color:#0f172a
    class run,rel ok
    class wait warn
    class rej bad
    class req,q1,q2 neutral
```

- At most `ARCSPOT_MAX_CONCURRENCY` requests execute at once. Up to `ARCSPOT_MAX_QUEUE_SIZE`
  more may wait for at most `ARCSPOT_QUEUE_TIMEOUT_SECONDS`. Everything else is rejected immediately.
- A new arrival never overtakes waiting requests: it may enter directly only when the queue is empty.
- Slots are represented by **explicit leases** (`AdmissionLease`). Releasing a lease runs in its own
  shielded task and is idempotent, so cancelling a request in the middle of a release cannot leak a slot
  ([ADR 0001](docs/adr/0001-leases-with-shielded-release.md)).

Observed with the mock provider (global limit 4, queue 10, two workers with 2 slots each):
**20 simultaneous requests produced exactly 14 successful responses and 6 immediate `503`s with
`Retry-After: 1`**: four executing, ten queued and the rest rejected.

> [!IMPORTANT]
> **Capacity planning rule.** Admission is global; worker capacity is per worker. A request that
> passes admission but finds no worker with a free slot is rejected, not queued. Keep
> `ARCSPOT_MAX_CONCURRENCY` close to the sum of the workers' `max_concurrency`.

### 6.2 Client limits

[`app/rate_limit.py`](app/rate_limit.py) implements one token bucket per client.

| Property | Behaviour |
|---|---|
| Algorithm | Token bucket: `ARCSPOT_RATE_LIMIT_CAPACITY` tokens, refilled at `ARCSPOT_RATE_LIMIT_REFILL_RATE` per second |
| Client key | The API key when keys are configured, otherwise the connection address |
| Memory bound | At most `ARCSPOT_RATE_LIMIT_MAX_CLIENTS` buckets; the least recently used client is evicted first |
| Rejection | `429` with `Retry-After` set to the time until the next token, rounded up, at least 1 s |
| Position | Before admission, so a noisy client never occupies a queue slot |

With [API keys](#api-keys-arcspot_api_keys_json), every key has its own bucket and can also have a **daily token
limit** ([`app/token_quota.py`](app/token_quota.py)). It counts prompt and completion tokens per UTC day:

1. Before admission, the request reserves its estimated prompt (one token per four UTF-8 bytes) plus `max_tokens`.
   If that does not fit in what is left, the answer is `429`. Concurrent requests therefore cannot pass the limit together.
2. When the request ends, the reservation is replaced by what it used:

| How the request ended | Tokens charged |
|---|---|
| Provider reported usage | The reported tokens |
| Stream without reported usage, including one cancelled or interrupted after content | Estimated prompt + one token per content chunk |
| Non-streaming response without reported usage, or cancelled | The whole reservation |
| Rejected, or failed before any content | Nothing |

llama.cpp streams report usage only with `LLAMA_CPP_STREAM_INCLUDE_USAGE=true`. Enable it for exact accounting.

#### Several gateways

By default these limits live in the memory of one gateway. With `ARCSPOT_REDIS_URL` set, every gateway that uses
the same Redis draws from the same request buckets and daily token limits, and daily usage survives a gateway restart
([`app/coordination.py`](app/coordination.py), [ADR 0004](docs/adr/0004-shared-client-limits-in-redis.md)).

| Situation | Behaviour |
|---|---|
| Redis fails or does not answer in time | Requests are still served. Each gateway applies the limits on its own until Redis answers again, then sends the token usage it recorded |
| Redis unreachable at startup | The gateway starts with its own limits and keeps trying to connect |
| A gateway crashes | Tokens it had reserved are returned after 15 minutes |

Admission, health, circuit breakers and dynamic registrations are still separate per gateway. Worker slots and token
budgets are separate too, unless they are [shared](#shared-worker-capacity). Give every gateway the same limits for
each key, and keep their clocks synchronised.

#### Shared worker capacity

Two gateways that route to the same server would each allow its full `max_concurrency` and `token_capacity`. With
`ARCSPOT_SHARE_WORKER_CAPACITY=true` and the same Redis, a gateway takes a lease in Redis before it uses a worker, and
the leases of all gateways together stay within the worker's limits
([ADR 0005](docs/adr/0005-shared-worker-capacity-in-redis.md)). When the preferred worker is full because of other
gateways, routing tries the next one. Configure each shared worker with the same `worker_id` and the same limits on
every gateway. Without this setting, divide `max_concurrency` and `token_capacity` between the gateways by hand.

| Situation | Behaviour |
|---|---|
| Redis fails or does not answer in time | Each gateway routes with its own limits until Redis answers again |
| A gateway crashes | Its leases expire after 60 seconds. A running gateway renews its own every 20 seconds, so long streams keep their slot |
| A request is cancelled while its lease is being taken | The lease is removed again |

Two gateway processes, a real Redis and one worker with three slots, twelve concurrent requests
([run](docs/validation/shared_worker_capacity.md)):

| Worker capacity | Peak requests at the worker | Limit |
|---|---:|---:|
| Per gateway | 6 | 3 |
| Shared through Redis | 3 | 3 |

### 6.3 Health-aware routing

[`app/orchestration.py`](app/orchestration.py) selects a worker in four steps, inside one lock so two
requests can never claim the same slot:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    all["all workers<br/>for the alias"] --> f1{"1 · eligible?<br/>HEALTHY or DEGRADED<br/>not excluded<br/>free slot + token budget"}
    f1 -- none --> no["503 · Retry-After"]
    f1 --> f2["2 · health tier<br/>HEALTHY beats DEGRADED"]
    f2 --> f3{"3 · every candidate<br/>has 3+ successes?"}
    f3 -- no --> cold["cold start<br/>least utilised<br/>tie: active requests, worker id"]
    f3 -- yes --> warm["warm routing<br/>lowest adjusted latency score"]
    cold --> lease(["worker lease"])
    warm --> lease

    classDef step fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef pick fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class all,f1,f2,f3 step
    class cold,warm,lease pick
    class no bad
```

1. **Eligibility.** The worker must be `HEALTHY` or `DEGRADED`, not excluded by this request, serve
   the requested model alias, have `active_requests < max_concurrency` and, when budgeted, enough tokens.
2. **Health first.** `HEALTHY` candidates always win over `DEGRADED` ones.
3. **Cold start.** Until *every* candidate has at least `ARCSPOT_ROUTER_MIN_SUCCESSFUL_EXECUTIONS`
   successes (default 3), the least-utilised worker is chosen (ties broken by active requests, then
   worker id). Routing on a handful of samples would be noise.
4. **Warm routing.** Once all candidates have history, the lowest adjusted latency wins:

```text
score = ewma_latency × (1 + utilisation) × (1 + recent_failure_rate)
```

| Term | Definition |
|---|---|
| `ewma_latency` | Exponentially weighted moving average of successful executions (`ARCSPOT_WORKER_PERFORMANCE_EWMA_ALPHA`, default `0.2`) |
| `recent_failure_rate` | `failed / attempts` among the attempts that finished in the last `ARCSPOT_ROUTER_FAILURE_WINDOW_SECONDS` (default `300`); `0` when there were none |
| `utilisation` | `active_requests / max_concurrency`; with a token budget, the greater of that and `reserved_tokens / token_capacity` |

Failures leave the score once they are older than the window, even if the worker received no traffic in
the meantime, so a recovered worker regains its ranking. The window only affects ranking: the minimum
history of step 3 still counts every success since the worker was registered.

Observed with a two-worker mock pool: eight concurrent requests were split four and four, and with
one worker unreachable every request was served by the healthy one while
`/v1/models/{id}/availability` reported `healthy: 1, unhealthy: 1`.

### 6.4 Token budgets

Request slots treat a 10-token prompt and a 4,000-token prompt as equal. A **token budget** makes the
real cost visible. It is optional and configured per worker with `token_capacity`.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    rq(["request<br/>messages + max_tokens"]) --> cnt["count prompt tokens<br/>native chat template + /tokenize"]
    cnt -- count failed or invalid --> skip["worker skipped<br/>(fail closed)"]
    cnt --> dem["demand =<br/>prompt_tokens + max_tokens"]
    dem --> ctx{"demand ≤<br/>max_context_tokens?"}
    ctx -- no --> skip
    ctx -- yes --> bud{"demand ≤<br/>available budget?"}
    bud -- no --> blk["budget blocked<br/>token_budget_rejections_total"]
    bud -- yes --> res["reserve with the worker lease<br/>released when the lease ends"]

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef warn fill:#fef9c3,stroke:#ca8a04,color:#422006
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef neutral fill:#f1f5f9,stroke:#475569,color:#0f172a
    class res ok
    class skip,blk warn
    class rq,cnt,dem,ctx,bud neutral
```

- Tokens are counted by the **backend's own tokenizer** (`llama.cpp` `/tokenize` applied to the chat
  template), not estimated in Python.
- A worker whose count fails is skipped rather than given an unbounded reservation.
- Reservations live on the same lease as the request slot, so they are released by the same shielded path.
- `ArcspotTokenBudgetInvariantViolation` alerts if `reserved + available ≠ capacity` or either goes negative.

### 6.5 Health monitoring

[`app/worker_health.py`](app/worker_health.py) answers *is the worker reachable and fast?* It calls
`health_check()` every `health_interval_seconds` with a hard timeout.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
stateDiagram-v2
    [*] --> UNKNOWN
    UNKNOWN --> HEALTHY: ok, fast
    UNKNOWN --> DEGRADED: ok but slow, or first failure
    HEALTHY --> DEGRADED: slow, or a failure
    DEGRADED --> HEALTHY: ok, fast
    DEGRADED --> UNHEALTHY: failures reach threshold
    HEALTHY --> UNHEALTHY: failures reach threshold
    UNHEALTHY --> HEALTHY: ok, fast

    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef warn fill:#fef9c3,stroke:#ca8a04,color:#422006
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef idle fill:#f1f5f9,stroke:#475569,color:#0f172a
    class HEALTHY good
    class DEGRADED warn
    class UNHEALTHY bad
    class UNKNOWN idle
```

| Outcome of one check | Resulting status | `arcspot_worker_health_status` |
|---|---|---:|
| Success, latency ≤ `degraded_latency_seconds` (1.5 s) | `HEALTHY` | `1` |
| Success but slow, or fewer than `failure_threshold` (3) consecutive failures | `DEGRADED` | `0.5` |
| `failure_threshold` consecutive failures or timeouts | `UNHEALTHY` | `0` |
| No check completed yet | `UNKNOWN` | `-1` |

A successful check resets the failure streak. Error messages are truncated to 1,000 characters before
being stored, so a misbehaving backend cannot bloat the health record.

### 6.6 Circuit breaking

[`app/circuit_breaker.py`](app/circuit_breaker.py) answers a different question: *are real requests failing?*
It reacts to inference outcomes, not probes.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: consecutive failures reach threshold (5)
    OPEN --> HALF_OPEN: recovery timeout (30 s), on next acquire
    HALF_OPEN --> CLOSED: single probe succeeds
    HALF_OPEN --> OPEN: probe fails or is abandoned
    note right of HALF_OPEN
        exactly one request probes
        all others are rejected
    end note

    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef warn fill:#fef9c3,stroke:#ca8a04,color:#422006
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class CLOSED good
    class HALF_OPEN warn
    class OPEN bad
```

| Rule | Detail |
|---|---|
| **Single probe** | In `HALF_OPEN` exactly one permit is a probe; every other acquire raises `CircuitOpen` and the worker is skipped. |
| **Generation-stamped permits** | Each permit stores the breaker generation it was issued in. A result from an older generation is ignored, so a slow success from before an outage cannot close a circuit that has just opened ([ADR 0002](docs/adr/0002-generation-tokens-for-stale-events.md)). |
| **Three outcomes** | `success` closes a probing circuit or resets the streak; `failure` counts toward opening; `abandon` counts nothing. |
| **Abandoned probe** | Returns the circuit to `OPEN` and restarts the recovery period **without** counting a failure, so a cancelled probe can never leave `HALF_OPEN` blocked. |
| **Retry hint** | `CircuitOpen` carries the remaining recovery time, used for the `503 Retry-After` when every candidate is open. |
| **Metrics never break requests** | Metric updates are wrapped and swallowed on the hot path. |

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    permit["breaker permit<br/>issued at generation g"] --> s["success()"]
    permit --> f["failure()"]
    permit --> a["abandon()<br/>client gave up"]
    s --> chk{"breaker still<br/>at generation g?"}
    f --> chk
    a --> chk
    chk -- no --> drop["late result ignored"]
    chk -- yes --> apply["outcome applied"]

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef neutral fill:#f1f5f9,stroke:#475569,color:#0f172a
    classDef stale fill:#e2e8f0,stroke:#64748b,color:#334155,stroke-dasharray:4 3
    class s,apply ok
    class f bad
    class a,permit,chk neutral
    class drop stale
```

### 6.7 Worker lifecycle and dynamic registration

Each managed worker runs through an explicit state machine
([`app/worker_runtime.py`](app/worker_runtime.py)):

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
stateDiagram-v2
    direction LR
    [*] --> CREATED
    CREATED --> STARTING
    STARTING --> RUNNING
    STARTING --> FAILED: startup error
    RUNNING --> STOPPING
    STOPPING --> STOPPED
    STOPPING --> FAILED: cleanup error
    STOPPED --> [*]

    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef trans fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef idle fill:#f1f5f9,stroke:#475569,color:#0f172a
    class RUNNING good
    class STARTING,STOPPING trans
    class FAILED bad
    class CREATED,STOPPED idle
```

Dynamic registration ([`app/dynamic_worker_registrar.py`](app/dynamic_worker_registrar.py)) is a
multi-step operation that must never leave half-registered state behind:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "activationBkgColor": "#e0f2fe", "labelBoxBkgColor": "#fee2e2", "labelBoxBorderColor": "#dc2626", "labelTextColor": "#7f1d1d", "loopTextColor": "#7f1d1d"}}}%%
sequenceDiagram
    autonumber
    participant API as Admin API
    participant R as Registrar
    participant D as Discovery
    participant WM as Worker manager
    participant MR as Model registry

    API->>R: register worker
    R->>R: reject id if registered, registering or being removed
    R->>D: register lease
    D-->>R: generation g
    critical startup, rolled back on any failure or cancellation
        R->>WM: create provider and worker runtime
        R->>MR: register model deployments
        R->>D: re-read lease
        D-->>R: still generation g and not expired
    option generation changed, lease expired, error or cancellation
        R->>MR: shielded rollback of deployments
        R->>WM: shielded rollback of runtime
        Note over R: rollback errors are attached to the original error as a note
    end
    R->>D: mark ACTIVE
```

1. Reject the id if it is already registered, registering or being removed.
2. Register a **lease** in discovery and capture its **generation**.
3. Create the provider and register the worker runtime and its model deployments.
4. Re-read the lease: if the generation changed or the lease expired during startup, abort.
5. Mark the worker `ACTIVE`.

Any failure after step 2, including a cancellation, triggers a **shielded rollback** of exactly what
was created. If rollback itself fails, that error is attached to the original one as a note instead
of replacing it.

**Removal** is asynchronous: `DELETE /admin/workers/{id}` answers `202`, the worker starts **draining**
(no new requests, in-flight requests finish) and is then revoked. If revocation fails, the reconciler
retries it. The reconciler runs every 5 seconds, removes workers whose lease expired and recovers
orphaned registrations.

**Renewal** has two modes, chosen at registration with `lease_renewal`:

| Mode | Who renews the lease | When the worker goes silent |
|---|---|---|
| `gateway` (default) | A gateway task, every third of the TTL | The worker stays registered until it is removed; health checks and the circuit breaker keep traffic away from it |
| `worker` | The worker, through `POST /admin/workers/{id}/heartbeat` | The lease expires after the TTL, then the reconciler drains and removes the worker |

A heartbeat carries the **generation** returned by the registration, so a process left over from an older
registration cannot renew a newer one. An expired or revoked lease cannot be revived: the worker has to
register again.

### 6.8 Cancellation safety

In `asyncio`, any `await` can be cancelled: client disconnects, timeouts and shutdown all do it. Most
resource leaks in async services are cancellations landing at the wrong moment. ARCSPOT applies three
rules everywhere:

| # | Rule | Guards against | ADR |
|---|---|---|---|
| 1 | Reservations are **explicit leases or permits**, never implicit | capacity that cannot be traced back to an owner | [0001](docs/adr/0001-leases-with-shielded-release.md) |
| 2 | Releases are **shielded and idempotent** | a cancellation interrupting the release itself | [0001](docs/adr/0001-leases-with-shielded-release.md) |
| 3 | Stale events are discarded by **generation**, not trusted by arrival | late results overwriting newer state | [0002](docs/adr/0002-generation-tokens-for-stale-events.md) |

Long-running loops (health monitors, the reconciler) also stop through an explicit flag in addition to
task cancellation. A provider that swallows `CancelledError` would otherwise keep a loop alive on
Python 3.12+, where `wait_for` no longer runs the awaited call in an inner task
([ADR 0003](docs/adr/0003-explicit-stop-flag-for-background-loops.md)). This is the reason the CI
matrix covers 3.11, 3.12 and 3.13.

## 7. Security model

The inference API is open by default and meant for a trusted network; configure
[API keys](#api-keys-arcspot_api_keys_json) to require authentication. The **administrative control plane**,
which can point the gateway at new backends, is locked down and fails closed.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    rq(["admin request"]) --> t{"ARCSPOT_ADMIN_TOKEN<br/>configured and valid?"}
    t -- no --> d503["503 · control plane disabled"]
    t -- yes --> b{"Bearer token matches?<br/>constant-time compare"}
    b -- no --> d401["401"]
    b -- yes --> e{"POST /admin/workers:<br/>endpoint passes policy?"}
    e -- allowlist missing or invalid --> p503["503 · policy unavailable"]
    e -- not allowed --> d403["403"]
    e -- yes --> ok["health-validated registration<br/>201"]

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef neutral fill:#f1f5f9,stroke:#475569,color:#0f172a
    class ok ok
    class d503,d401,p503,d403 bad
    class rq,t,b,e neutral
```

| Control | Implementation |
|---|---|
| **Admin token** | `ARCSPOT_ADMIN_TOKEN` must be ≥ 32 ASCII characters without whitespace. If it is missing or weak, every admin route returns `503` instead of running unauthenticated. |
| **Comparison** | `secrets.compare_digest` on the encoded token, so response time does not leak how much of a guess was correct. |
| **Endpoint allowlist** | `ARCSPOT_ADMIN_ALLOWED_ENDPOINTS` is a JSON array of exact URLs. Missing, empty or malformed → registration disabled (`503`). |
| **Endpoint shape** | Only `http(s)://<IPv4>:<port>/v1` in canonical form. Hostnames, IPv6, extra paths and non-canonical spellings are rejected. |
| **Network scope** | Only `127.0.0.1` and private ranges `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`. |
| **Payload limits** | `worker_id` matches `^[A-Za-z0-9][A-Za-z0-9_.-]*$` (≤ 128); `max_concurrency` 1–32; `lease_ttl_seconds` 5–3600; `lease_renewal` `gateway` or `worker`; exactly one model; provider `llama_cpp` only. |
| **API keys** | Optional. With `ARCSPOT_API_KEYS_JSON` set, every `/v1/*` route needs a known key. Only SHA-256 digests are configured, never the keys. An invalid or empty list stops the gateway at startup instead of leaving it open. API keys do not open admin routes, and the admin token is refused as an API key. |
| **Redis** | Optional. It holds key ids or client addresses, token counts and worker ids with their leases, never keys or prompts. Anyone who can write to it can reset the limits or fill a worker, so keep it on a private network with a password; use `rediss://` for TLS. |
| **Diagnostics** | `/workers/health` and `/workers/performance` sit behind the same token, because they reveal topology. |

> [!WARNING]
> **Without API keys, anyone who can reach the gateway can use it.** `/health` and `/metrics` stay open even with
> keys, and `/metrics` shows key ids and their token usage. The gateway serves plain HTTP, so put TLS in front of it
> before sending keys over a network. See [limitations](#18-known-limitations).

---

# Part III · Operating ARCSPOT

## 8. Observability

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    subgraph GW["Gateway process"]
        m["/metrics<br/>arcspot_*"]
        h["/health · /workers/*<br/>/v1/models/{id}/availability"]
        log["structured log<br/>one line per request"]
    end
    prom[("Prometheus<br/>scrape every 5 s<br/>12 alert rules")]
    graf["Grafana<br/>17-panel dashboard"]
    bench["benchmark.py<br/>JSON report"]
    diag["analyze_diagnostics.py<br/>latency attribution"]

    m --> prom --> graf
    log --> diag
    bench --> diag

    classDef src fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef sink fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef tool fill:#f1f5f9,stroke:#475569,color:#0f172a
    class m,h,log src
    class prom,graf sink
    class bench,diag tool
```

### Endpoints

| Endpoint | Auth | Purpose |
|---|:---:|---|
| `GET /health` | | Gateway liveness, service name and version |
| `GET /v1/models/{id}/availability` | 🔑 | Healthy, degraded, unhealthy and unknown deployments, free capacity, routable workers |
| `GET /workers/health` | 🔐 | Per-worker health, circuit breaker state and runtime state |
| `GET /workers/performance` | 🔐 | Per-worker attempts, successes, failures, attempts and failures inside the routing window, EWMA latency |
| `GET /metrics` | | Prometheus exposition |

### Metrics

Selected metrics, all prefixed `arcspot_`:

| Area | Metrics |
|---|---|
| Gateway | `http_requests_total`, `http_request_duration_seconds` |
| Admission | `inference_active_requests`, `inference_waiting_requests`, `inference_queue_wait_seconds`, `inference_queue_rejected_total`, `inference_queue_timeouts_total`, `rate_limit_rejected_total` |
| API keys | `api_key_auth_failures_total`, `api_key_tokens_total` and `api_key_token_limit_rejected_total` (both by `key_id`) |
| Coordination | `coordination_degraded` (`1` while Redis is configured but unreachable), `coordination_errors_total`, `coordination_pending_settlements`, `shared_worker_capacity_full_total` (by `worker_id`) |
| Inference | `inference_outcomes_total`, `time_to_first_chunk_seconds`, `stream_chunks_total`, `stream_chunk_interarrival_seconds`, `generation_duration_seconds`, `generation_tokens_total`, `generation_tokens_per_second`, `provider_generation_*` |
| Routing | `worker_routing_decisions_total`, `worker_routing_duration_seconds`, `worker_routing_unavailable_total`, `worker_active_requests`, `worker_available_capacity`, `worker_max_concurrency`, `worker_utilization_ratio` |
| Worker performance | `worker_inference_attempts_total`, `worker_inference_executions_total`, `worker_inference_latency_seconds`, `worker_inference_latency_ewma_seconds`, `worker_inference_consecutive_failures` |
| Health | `worker_health_status` (`1` / `0.5` / `0` / `-1`), `worker_health_checks_total`, `worker_health_latency_seconds`, `worker_health_consecutive_failures` |
| Circuit breaker | `circuit_breaker_state`, `circuit_breaker_transitions_total`, `circuit_breaker_rejected_total` |
| Token budget | `worker_token_capacity`, `worker_reserved_tokens`, `worker_available_tokens`, `worker_token_utilization_ratio`, `token_budget_rejections_total` |
| Tokenization | `tokenization_active`, `tokenization_duration_seconds`, `tokenization_requests_total` |
| Discovery | `discovery_expired_workers_total`, `discovery_removed_workers_total`, `discovery_cleanup_failures_total`, `discovery_draining_workers` |
| Host and process | `process_*`, `system_*`, `resource_monitor_up` |

### Per-request diagnostics

Every request writes one structured log line with a timing breakdown in milliseconds:

```text
diagnostic_id  provider  worker_id  streaming  outcome
admission_wait_ms  routing_ms  ttft_ms  generation_ms  inference_ms  total_ms
```

[`scripts/analyze_diagnostics.py`](scripts/analyze_diagnostics.py) correlates these lines with a
benchmark report, so latency can be attributed to queueing, routing, time to first token or generation.

### Alert rules

[`observability/rules/arcspot-alerts.yml`](observability/rules/arcspot-alerts.yml) defines 12 rules:

| Alert | Severity | Fires when |
|---|---|---|
| `ArcspotGatewayDown` | 🔴 critical | the gateway target is down for 30 s |
| `ArcspotWorkerUnhealthy` | 🔴 critical | a worker reports `UNHEALTHY` for 30 s |
| `ArcspotTokenBudgetInvariantViolation` | 🔴 critical | reserved or available tokens go negative, or `reserved + available ≠ capacity`, for 30 s |
| `ArcspotInferenceFailureRateHigh` | 🟠 warning | more than 5% of inferences fail (5 min window) for 2 min |
| `ArcspotRoutingLatencyHigh` | 🟠 warning | routing latency P95 exceeds 50 ms (5 min window) for 2 min |
| `ArcspotWorkerUtilizationHigh` | 🟠 warning | worker utilisation stays above 90% for 2 min |
| `ArcspotWorkerSaturated` | 🟠 warning | a worker has no free slot for 2 min |
| `ArcspotWorkerUnknown` | 🟠 warning | a worker stays `UNKNOWN` for 1 min |
| `ArcspotCircuitBreakerOpen` | 🟠 warning | a circuit stays open for 1 min |
| `ArcspotQueueRejections` | 🟠 warning | any admission rejection in the last 5 min |
| `ArcspotTokenBudgetUtilizationHigh` | 🟠 warning | token utilisation stays above 90% for 2 min |
| `ArcspotTokenBudgetRejections` | 🟠 warning | any token-budget rejection in the last 5 min |

### Dashboard

The provisioned Grafana dashboard ([`observability/grafana/`](observability/grafana)) has 17 panels:
request rate, inference tokens/s, HTTP and inference P95 latency, worker utilisation, health status,
active and waiting requests, available and maximum capacity, inference outcomes, circuit breaker state,
queue and rate-limit rejections, routing P95, scrape health and health-check latency.

The local [Prometheus configuration](observability/prometheus.yml) scrapes every 5 s and defines two jobs:
`arcspot-gateway` (port `8001`) and `arcspot-gateway-experimental` (port `8002`). Native benchmarks
sent directly to llama.cpp bypass the gateway's inference counters. [Docker Compose](#run-the-whole-stack-with-docker-compose)
uses its own configuration in [`observability/docker/`](observability/docker), with the same alert rules and dashboard.

> [!NOTE]
> The dashboard provisioning file reads the repository location from the `ARCSPOT_HOME` environment
> variable. `scripts/start_arcspot.ps1` and `compose.yaml` set it for the Grafana they start. When you start Grafana
> another way, set `ARCSPOT_HOME` to the absolute path of your clone and `GF_PATHS_PROVISIONING` to
> `<your clone>/observability/grafana/provisioning` in Grafana's environment first.

## 9. API reference

| Method | Endpoint | Auth | Success | Purpose |
|---|---|:---:|:---:|---|
| `POST` | `/v1/chat/completions` | 🔑 | `200` | Chat completion, JSON or SSE streaming |
| `GET` | `/v1/models` | 🔑 | `200` | List public model aliases |
| `GET` | `/v1/models/{model_id}/availability` | 🔑 | `200` | Operational availability of a model (`404` if unknown) |
| `GET` | `/health` | | `200` | Gateway health |
| `GET` | `/metrics` | | `200` | Prometheus metrics |
| `GET` | `/workers/health` | 🔐 | `200` | Worker health |
| `GET` | `/workers/performance` | 🔐 | `200` | Worker performance |
| `GET` | `/admin/workers` | 🔐 | `200` | List managed workers, including token budget state |
| `GET` | `/admin/workers/{worker_id}` | 🔐 | `200` | One worker (`404` if unknown) |
| `GET` | `/admin/deployments` | 🔐 | `200` | Alias-to-worker deployments and capabilities |
| `POST` | `/admin/workers` | 🔐 | `201` | Register an allowlisted llama.cpp endpoint after health validation |
| `POST` | `/admin/workers/{worker_id}/heartbeat` | 🔐 | `200` | Renew the lease of a worker registered with `lease_renewal: "worker"` |
| `DELETE` | `/admin/workers/{worker_id}` | 🔐 | `202` | Begin draining, then revoke, a dynamically registered worker |

<sub>🔐 requires the admin bearer token ([security model](#7-security-model)). 🔑 requires an API key when [keys are configured](#api-keys-arcspot_api_keys_json). Interactive documentation is served at `/docs`.</sub>

### Chat request fields

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | string | `arcspot-mock` | Public model alias |
| `messages` | list | required | At least one message; `role` is `system`, `user` or `assistant` |
| `stream` | bool | `false` | `true` returns Server-Sent Events |
| `max_tokens` | int | `24` | 1 to 512 |
| `temperature` | float | `0.0` | 0 to 2 |
| `request_id` | string | generated | Optional correlation id, echoed in `X-Request-ID` and the completion `id` |

Unknown fields are ignored, not rejected.

### Status codes

| Code | Where | Meaning |
|---|---|---|
| `200` | chat, reads | Success. For streams, also used when a provider error is reported in-band |
| `201` / `202` | admin | Worker registered / removal accepted (draining) |
| `401` | chat, models, admin | Missing or wrong API key or admin token |
| `403` | admin | Worker endpoint not authorised by policy |
| `404` | chat, availability, admin | Unknown model alias or worker |
| `409` | admin | Registration conflict, the worker registration changed during removal or renewal, or the lease expired |
| `422` | all | Request body failed validation |
| `429` | chat | Rate limit or daily token limit exceeded |
| `502` | chat | Provider failed on every eligible worker (non-streaming; a stream reports it in-band) |
| `503` | chat, admin | Capacity exhausted, no capable deployment, or admin plane disabled |

### Register a worker at runtime

```bash
export ARCSPOT_ADMIN_TOKEN="<at least 32 characters>"
export ARCSPOT_ADMIN_ALLOWED_ENDPOINTS='["http://127.0.0.1:9932/v1"]'
# start the gateway with these variables, then:

curl -s -X POST http://127.0.0.1:8000/admin/workers \
  -H "Authorization: Bearer ${ARCSPOT_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
        "worker_id": "llama-b",
        "endpoint": "http://127.0.0.1:9932/v1",
        "max_concurrency": 2,
        "token_capacity": 2048,
        "lease_ttl_seconds": 30,
        "models": [{"id": "arcspot-chat", "model_name": "Qwen2.5-0.5B-Instruct",
                    "capabilities": {"streaming": true, "max_context_tokens": 4096, "max_output_tokens": 512}}]
      }'

# drain and remove it
curl -s -X DELETE http://127.0.0.1:8000/admin/workers/llama-b \
  -H "Authorization: Bearer ${ARCSPOT_ADMIN_TOKEN}"
```

### Renew the lease from the worker

Add `"lease_renewal": "worker"` to the registration body above. The `201` response then also contains
`generation`, `lease_ttl_seconds` and `lease_renewal`. Send the first heartbeat right after registering,
because the lease already started during health validation, and then one every third of the TTL:

```bash
curl -s -X POST http://127.0.0.1:8000/admin/workers/llama-b/heartbeat \
  -H "Authorization: Bearer ${ARCSPOT_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"generation": "<generation from the registration response>"}'
# {"worker_id": "llama-b", "lease_ttl_seconds": 30.0, "expires_in_seconds": 30.0}
```

On `404` or `409` the registration is gone, replaced or expired: stop sending heartbeats and register
again. Registration answers `409` until the expired worker has finished draining and the reconciler has
removed it, so retry with a delay.

### Client examples

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "arcspot-chat", "messages": [{"role": "user", "content": "Explain inference orchestration."}], "max_tokens": 64}'
```

Streaming returns `chat.completion.chunk` events, an optional final `usage` chunk and `data: [DONE]`:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "arcspot-chat", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

Any OpenAI client works by changing the base URL. If the gateway has API keys configured, pass one as
`api_key` (or as `Authorization: Bearer <key>` with curl); otherwise the value is ignored:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="arcspot-chat",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=32,
)
print(response.choices[0].message.content)

for chunk in client.chat.completions.create(
    model="arcspot-chat",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## 10. Streaming client contract

Once the first SSE byte is sent, the HTTP status can no longer change. ARCSPOT therefore ends every
stream in exactly one of two well-formed ways, and a correct client must tell them apart.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    s(["HTTP 200<br/>stream opens"]) --> c["content chunks<br/>id = chatcmpl-request_id"]
    c --> fin["chunk with finish_reason"]
    c --> err["data: error<br/>type inference_provider_error"]
    fin --> d1["[DONE]"]
    err --> d2["[DONE]"]
    d1 --> ok["✅ complete answer"]
    d2 --> part["⚠️ partial answer<br/>mark incomplete, do not trust"]

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef warn fill:#fef9c3,stroke:#ca8a04,color:#422006
    classDef neutral fill:#f1f5f9,stroke:#475569,color:#0f172a
    class ok,fin,d1 ok
    class part,err,d2 warn
    class s,c neutral
```

| Rule | Detail |
|---|---|
| Status | `200` stays in effect for the whole stream, including the error path |
| Identity | Every chunk carries `id = chatcmpl-<request id>`, matching `X-Request-ID` |
| Terminal event | Exactly one: a `finish_reason`, **or** an `inference_provider_error`. The error follows partial content, or arrives alone when every eligible worker failed before producing any |
| Terminator | `[DONE]` always closes the stream and nothing may follow it |
| Failover | Only before the first content chunk; partial output is never replayed elsewhere |

### Verify a trace offline

[`scripts/check_stream_capture.py`](scripts/check_stream_capture.py) is a reference client check. It
classifies a saved trace without contacting the gateway, and works from a fresh checkout with the two
bundled examples, one for each terminal outcome:

```bash
python scripts/check_stream_capture.py examples/stream_capture/complete.json
# Result: complete
# Content chunks: 1
# Generation finished successfully.

python scripts/check_stream_capture.py examples/stream_capture/partial_error.json
# Result: partial_error
# Content chunks: 1
# Generation failed after partial content.
```

Both examples are minimal illustrative traces with demo identifiers, not evidence from a measured run.

| Exit code | Classification | Meaning |
|:---:|---|---|
| `0` | `complete` | Content, a `finish_reason`, then `[DONE]` |
| `2` | `partial_error` | Content, a provider error, then `[DONE]`: the answer is incomplete |
| `1` | `invalid` | Wrong status, missing id, malformed JSON, events after `[DONE]`, error without content or in the wrong position, or no terminal outcome: there is no usable answer |

To capture your own trace from a running gateway:
`python scripts/capture_stream_contract.py --gateway http://127.0.0.1:8002 --model arcspot-chat`.

## 11. Configuration

Configuration comes from environment variables (a `.env` file is loaded if present). See
[`.env.example`](.env.example).

<details>
<summary><strong>Provider</strong></summary>

<br/>

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_PROVIDER` | `mock` | `mock`, `llama_cpp` or `ollama`. The bundled `.env.example` selects `llama_cpp`. |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:9931/v1` | llama.cpp OpenAI-compatible endpoint |
| `LLAMA_CPP_MODEL` | `Qwen2.5-0.5B-Instruct` | Model name sent to the server |
| `LLAMA_CPP_TIMEOUT_SECONDS` | `180` | Provider request timeout |
| `LLAMA_CPP_STREAM_INCLUDE_USAGE` | `false` | Request token usage in streaming responses. A pool entry can override this with `stream_include_usage`. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `180` | Provider request timeout |
| `ARCSPOT_MOCK_TOKENS` | `24` | Tokens produced by the mock provider |
| `ARCSPOT_MOCK_TOKEN_DELAY_MS` | `35` | Delay per mock token |

</details>

<details>
<summary><strong>Admission and rate limiting</strong></summary>

<br/>

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_MAX_CONCURRENCY` | `2` | Global admission slots |
| `ARCSPOT_MAX_QUEUE_SIZE` | `10` | Requests allowed to wait |
| `ARCSPOT_QUEUE_TIMEOUT_SECONDS` | `30` | Maximum queue wait |
| `ARCSPOT_RATE_LIMIT_CAPACITY` | `60` | Token bucket size per client; default for API keys |
| `ARCSPOT_RATE_LIMIT_REFILL_RATE` | `1` | Tokens added per second; default for API keys |
| `ARCSPOT_RATE_LIMIT_MAX_CLIENTS` | `10000` | Tracked addresses before LRU eviction; not used with API keys |
| `ARCSPOT_API_KEYS_JSON` | Unset | [API keys](#api-keys-arcspot_api_keys_json) and their limits. Unset leaves the inference routes open |
| `ARCSPOT_REDIS_URL` | Unset | Redis that [shares client limits](#several-gateways) between gateways, for example `redis://:password@host:6379/0` |
| `ARCSPOT_REDIS_TIMEOUT_SECONDS` | `0.25` | Longest wait for Redis before a gateway uses its own limits |
| `ARCSPOT_SHARE_WORKER_CAPACITY` | `false` | With `true`, gateways on the same Redis [share the slots and token budget](#shared-worker-capacity) of workers with the same `worker_id` |

</details>

<details>
<summary><strong>Routing, health and circuit breaking</strong></summary>

<br/>

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_ROUTER_MIN_SUCCESSFUL_EXECUTIONS` | `3` | Successes every candidate needs before latency-based routing |
| `ARCSPOT_WORKER_PERFORMANCE_EWMA_ALPHA` | `0.2` | Smoothing factor for EWMA latency |
| `ARCSPOT_ROUTER_FAILURE_WINDOW_SECONDS` | `300` | How long a finished attempt counts towards the failure rate used in routing |
| `ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS` | `10` | Health check period |
| `ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS` | `3` | Health check timeout |
| `ARCSPOT_WORKER_HEALTH_FAILURE_THRESHOLD` | `3` | Consecutive failures before `UNHEALTHY` |
| `ARCSPOT_WORKER_HEALTH_DEGRADED_LATENCY_SECONDS` | `1.5` | Latency above which a worker is `DEGRADED` |
| `ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Consecutive failures before the circuit opens |
| `ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS` | `30` | Time in `OPEN` before a probe is allowed |

</details>

<details>
<summary><strong>Single-worker mode, admin plane and monitoring</strong></summary>

<br/>

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_WORKER_ID` | `llama_cpp-local` | Worker id in single-worker mode |
| `ARCSPOT_WORKER_MAX_CONCURRENCY` | Inherits the global concurrency limit | Single-worker request slots |
| `ARCSPOT_WORKER_TOKEN_CAPACITY` | Unset | Optional logical token budget in single-worker mode |
| `ARCSPOT_ADMIN_TOKEN` | Unset | Bearer token for admin routes and worker diagnostics (≥ 32 ASCII chars, no whitespace) |
| `ARCSPOT_ADMIN_ALLOWED_ENDPOINTS` | Unset | JSON array of exact backend URLs permitted for dynamic registration |
| `ARCSPOT_RESOURCE_MONITOR_INTERVAL_SECONDS` | `1.0` | CPU, memory and process sampling period |

</details>

### Worker pool (`ARCSPOT_WORKERS_JSON`)

A JSON list that replaces single-worker mode and lets several workers serve the same alias:

```json
[
  {
    "worker_id": "llama-a",
    "provider": "llama_cpp",
    "max_concurrency": 2,
    "token_capacity": 2048,
    "provider_options": {"base_url": "http://127.0.0.1:9931/v1", "model": "Qwen2.5-0.5B-Instruct", "timeout": 180},
    "runtime_options": {"health_interval_seconds": 10, "circuit_failure_threshold": 5, "circuit_recovery_seconds": 30},
    "models": [
      {
        "id": "arcspot-chat",
        "model_name": "Qwen2.5-0.5B-Instruct",
        "capabilities": {"streaming": true, "max_context_tokens": 4096, "max_output_tokens": 512}
      }
    ]
  }
]
```

| Key | Notes |
|---|---|
| `worker_id` | Unique, required |
| `provider` | `mock`, `llama_cpp` or `ollama` |
| `max_concurrency` | Integer ≥ 1, default 1 |
| `token_capacity` | Optional per-worker budget. Each active request reserves its counted prompt tokens plus its output limit. |
| `provider_options` | Validated per provider; the mock provider accepts none |
| `runtime_options` | `health_interval_seconds`, `health_timeout_seconds`, `health_failure_threshold`, `degraded_latency_seconds`, `circuit_failure_threshold`, `circuit_recovery_seconds` |
| `models` | Public aliases served by this worker (`id`, `model_name`, `capabilities`) |

Configuration is validated strictly at startup: unknown keys, wrong types and duplicate worker ids or
aliases are rejected with a precise error.

> [!WARNING]
> **Declare capabilities.** A deployment matches a request only if its declared capabilities cover it.
> The gateway always sends `max_tokens`, so a deployment **without `max_output_tokens`** never matches,
> and one **without `"streaming": true`** never serves `stream: true`. Both cases return `503`
> ("No deployment ... supports the requested capabilities").

### API keys (`ARCSPOT_API_KEYS_JSON`)

Create a key for each client. The script prints the key once, together with its configuration entry:

```bash
python scripts/generate_api_key.py team-a
```

Add the entry to a JSON list, with limits if you want them, and restart the gateway:

```json
[
  {
    "id": "team-a",
    "key_sha256": "<64 hexadecimal digits from the script>",
    "rate_limit_capacity": 120,
    "rate_limit_refill_rate": 2,
    "daily_token_limit": 200000
  }
]
```

| Key | Notes |
|---|---|
| `id` | Unique name of the client, used in metrics |
| `key_sha256` | SHA-256 digest of the key, unique. Use generated keys: the digest of a guessable one can be reversed. |
| `rate_limit_capacity`, `rate_limit_refill_rate` | Optional request bucket. Default: `ARCSPOT_RATE_LIMIT_CAPACITY` and `ARCSPOT_RATE_LIMIT_REFILL_RATE` |
| `daily_token_limit` | Optional prompt plus completion tokens per UTC day. Without it, usage is counted but not limited. |

To rotate a key, configure the new one under another `id`, move the client, then
remove the old entry. The bundled benchmark, probe and launcher scripts do not send an API key, so run them against
a gateway without keys.

## 12. Quickstart

| Setup | Gateway port |
|---|---|
| Standalone examples, Docker Compose | `8000` |
| Windows launcher, main gateway | `8001` |
| Two-worker experiments, experimental gateway | `8002` |

### Step 1 · Run without a model (mock provider)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

ARCSPOT_PROVIDER=mock uvicorn app.main:app --host 127.0.0.1 --port 8000
```

<details>
<summary>PowerShell equivalent</summary>

```powershell
$env:ARCSPOT_PROVIDER = "mock"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

</details>

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mock", "messages": [{"role": "user", "content": "Hello"}]}'
curl -s http://127.0.0.1:8000/metrics | head
```

### Run the whole stack with Docker Compose

This starts the gateway with the mock provider, Prometheus and Grafana, already connected to each other.
It needs Docker with Compose v2, and no model or GPU:

```bash
docker compose up --build --detach --wait
```

| Service | Address | Notes |
|---|---|---|
| Gateway | <http://127.0.0.1:8000> | Mock provider; send `"model": "mock"` as in Step 1 |
| Prometheus | <http://127.0.0.1:9090> | Scrapes the gateway every 5 s, with the 12 alert rules loaded |
| Grafana | <http://127.0.0.1:3000/d/arcspot-infra> | Sign in as `admin` / `admin` |

Send a few requests and the dashboard fills in. *Inference Tokens / Second* stays empty with the mock
provider, because its token counts are synthetic and are not recorded as generated tokens.

```bash
docker compose down             # stop, keep the metrics and Grafana data
docker compose down --volumes   # stop and delete them
```

These optional variables are read from the shell or from `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_GATEWAY_PORT`, `ARCSPOT_PROMETHEUS_PORT`, `ARCSPOT_GRAFANA_PORT` | `8000`, `9090`, `3000` | Host ports. Change them if the Windows launcher is running, because it also uses `9090` and `3000`. |
| `ARCSPOT_GRAFANA_PASSWORD` | `admin` | Grafana admin password, applied only when the Grafana volume is first created |
| `ARCSPOT_API_KEYS_JSON` | Unset | [API keys](#api-keys-arcspot_api_keys_json) for the gateway |
| `ARCSPOT_ADMIN_TOKEN` | Unset | Admin token for the gateway |

Other gateway settings in `.env` are ignored here, including `ARCSPOT_PROVIDER`, so the stack always starts
with the mock. Ports are published on `127.0.0.1` only: the gateway is open unless API keys are set.
Without keys, requests from the host usually reach the container from one Docker address and share one rate limit.

<details>
<summary>Use a llama.cpp server running on the host</summary>

Create `compose.override.yaml` next to `compose.yaml`; Compose merges it automatically:

```yaml
services:
  gateway:
    environment:
      ARCSPOT_PROVIDER: llama_cpp
      ARCSPOT_WORKER_ID: llama-local
      LLAMA_CPP_BASE_URL: http://host.docker.internal:9931/v1
      LLAMA_CPP_MODEL: Qwen2.5-0.5B-Instruct
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

On Linux, llama.cpp must listen on an address that containers can reach, not only on `127.0.0.1`.

</details>

<details>
<summary>Run two gateways that share client limits</summary>

[`compose.multi-gateway.yaml`](compose.multi-gateway.yaml) adds a second gateway on port `8003`
(`ARCSPOT_GATEWAY_B_PORT`) and a Redis that only the containers can reach:

```bash
docker compose -f compose.yaml -f compose.multi-gateway.yaml up --build --detach --wait
```

Requests sent to both ports count towards the same limits. Prometheus still scrapes only the first gateway.
Pass the same two `-f` options to `docker compose down`.

</details>

### Run it on Kubernetes

[`deploy/kubernetes`](deploy/kubernetes/README.md) runs two gateways with the mock provider and a Redis that shares
their client limits. It needs Docker, [kind](https://kind.sigs.k8s.io/) and kubectl, and no model or GPU:

```bash
docker build -t arcspot-gateway:local .
kind create cluster --name arcspot
kind load docker-image arcspot-gateway:local --name arcspot
kubectl apply -k deploy/kubernetes
```

The [guide](deploy/kubernetes/README.md) covers sending requests, API keys, scaling and what CI checks on a real cluster.

### Step 2 · Connect llama.cpp

Start a llama.cpp server that exposes an OpenAI-compatible `/v1` endpoint, for example:

```bash
llama-server -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --port 9931
```

Then point ARCSPOT at it:

```bash
cp .env.example .env      # Windows: Copy-Item .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Step 3 · Two workers behind one alias

> [!TIP]
> The `/workers/health` and `/workers/performance` endpoints require `ARCSPOT_ADMIN_TOKEN`
> (at least 32 ASCII characters without whitespace) configured before starting the gateway.

Set `ARCSPOT_WORKERS_JSON` to two entries that share `"id": "arcspot-chat"`, as in
[section 11](#11-configuration), and set `ARCSPOT_MAX_CONCURRENCY` to the sum of their slots. Then:

```bash
curl -s http://127.0.0.1:8000/v1/models/arcspot-chat/availability
curl -s -H "Authorization: Bearer ${ARCSPOT_ADMIN_TOKEN}" http://127.0.0.1:8000/workers/performance
```

### Step 4 · Measure it

```bash
python scripts/benchmark.py --url http://127.0.0.1:8000 --requests 20 --concurrency 1 --warmup 2 --max-tokens 32 \
  --model arcspot-chat --hardware "<your CPU/GPU>"
```

### Scripts

| Group | Script | Purpose |
|---|---|---|
| **Benchmark** | [`benchmark.py`](scripts/benchmark.py) | Streaming benchmark with latency, TTFT and generation percentiles; writes a JSON report |
| | [`analyze_diagnostics.py`](scripts/analyze_diagnostics.py) | Correlates a benchmark with the gateway's per-request timing log |
| | [`analyze_performance.py`](scripts/analyze_performance.py) | Analyses a consolidated benchmark report |
| | [`compare_benchmarks.py`](scripts/compare_benchmarks.py) | Compares benchmark runs |
| | [`compare_native_gateway.py`](scripts/compare_native_gateway.py) | Compares the native C++ benchmark with `llama-server` and gateway runs |
| | [`benchmark_vllm.py`](scripts/benchmark_vllm.py) | Compares one GPU, two replicas and tensor parallelism with vLLM ([guide](benchmarks/vllm/README.md)) |
| | [`live_inference_probe.py`](scripts/live_inference_probe.py) | Generates steady real traffic to watch in Grafana |
| **Streaming contract** | [`capture_stream_contract.py`](scripts/capture_stream_contract.py) | Sends one streaming request and saves the client-visible SSE events |
| | [`check_stream_capture.py`](scripts/check_stream_capture.py) | Classifies a saved trace offline (`complete` / `partial_error` / `invalid`) |
| **Fault experiments** | [`profile_inflight_failover.py`](scripts/profile_inflight_failover.py) | Interrupts one active native task and verifies non-streaming retry |
| | [`profile_stream_interruption.py`](scripts/profile_stream_interruption.py) | Interrupts a native task after SSE content was delivered |
| | [`finalize_inflight_public.py`](scripts/finalize_inflight_public.py) / [`finalize_stream_interruption.py`](scripts/finalize_stream_interruption.py) | Audit saved runs and verify recovered worker health |
| **Profiling** | [`profile_inference.py`](scripts/profile_inference.py) | Runs the benchmark with experiment telemetry and comparisons |
| | [`profile_gateway_stages.py`](scripts/profile_gateway_stages.py) | Profiles gateway stages from Prometheus counter deltas |
| | [`profile_prefill.py`](scripts/profile_prefill.py) | Compares native prefill with prompt caching disabled and enabled |
| | [`profile_native_decode_fixed.py`](scripts/profile_native_decode_fixed.py) / [`profile_decode_gpu_capture.py`](scripts/profile_decode_gpu_capture.py) | Fixed-output native decode benchmark and GPU sampling |
| **Deployment** | [`test_kubernetes.py`](scripts/test_kubernetes.py) | Checks shared limits, a rolling restart and a Redis outage on a test cluster |
| **Access** | [`generate_api_key.py`](scripts/generate_api_key.py) | Creates an API key and its configuration entry |
| **Windows environment** | [`start_arcspot.ps1`](scripts/start_arcspot.ps1) / [`stop_arcspot.ps1`](scripts/stop_arcspot.ps1) | Start and stop the local environment |
| | [`start_gateway_multiworker.ps1`](scripts/start_gateway_multiworker.ps1), [`start_gateway_budget2048.ps1`](scripts/start_gateway_budget2048.ps1) | Launch the two-worker and token-budget gateways |
| | [`test_multiworker_isolation.ps1`](scripts/test_multiworker_isolation.ps1) / [`test_multiworker_recovery.ps1`](scripts/test_multiworker_recovery.ps1) | Drive the isolation and recovery rounds |

---

# Part IV · Evidence

## 13. Validation and performance

ARCSPOT has been exercised end to end through a real `llama.cpp` server. The narrative version of
these experiments, including what went wrong along the way, is in the
[engineering write-up](https://arcspots.github.io/arcspot-ai-infrastructure/).

The raw data is in [`benchmarks/`](benchmarks/README.md), and
[a test](tests/test_benchmark_evidence.py) recomputes the numbers below from it.

### Single-host, two-worker reliability validation

**Setup.** The gateway and both `llama.cpp` workers ran on the same Windows host. The workers listened
on ports `9931` and `9932` and served `arcspot-chat` through the gateway on port `8002`.
Both processes ran Qwen2.5-0.5B-Instruct (GGUF Q4_K_M) on the same GTX 1050 using Vulkan.
The gateway admitted four concurrent requests, with two slots and a logical budget of 2,048 tokens per worker.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "cScale0": "#0284c7", "cScale1": "#dc2626", "cScale2": "#16a34a", "cScaleLabel0": "#ffffff", "cScaleLabel1": "#ffffff", "cScaleLabel2": "#ffffff", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
timeline
    title Two-worker reliability run · 100 / 100 requests succeeded
    section Distribution
        Baseline : 40 / 40 OK : llama-9931 served 20 : llama-9932 served 20
    section Isolation
        llama-9932 stopped : reported unhealthy after 7.18 s
        Isolation batch : 20 / 20 OK : all 20 on llama-9931
    section Recovery
        llama-9932 relaunched : routable again after 3.63 s
        Recovery batch : 40 / 40 OK : 20 and 20
```

| Round | Successful / attempted | `llama-9931` | `llama-9932` |
|---|---:|---:|---:|
| Baseline distribution | 40 / 40 | 20 | 20 |
| Isolation after the gateway marked `llama-9932` unhealthy | 20 / 20 | 20 | 0 |
| Recovery | 40 / 40 | 20 | 20 |
| **Total** | **100 / 100** | **60** | **40** |

Every request generated 64 tokens, for **6,400 completion tokens** reported by the servers.
Both detection times include the polling interval. The isolation batch began after the health transition.

| Batch | Client concurrency | Completion tokens/s | Client latency P95 |
|---|---:|---:|---:|
| Distribution | 4 | 110.48 | 2.444 s |
| Isolation | 2 | 91.67 | 1.714 s |
| Recovery | 4 | 104.95 | 2.522 s |

Each row describes one batch. The isolation batch also used lower concurrency, so these figures
cannot establish a performance advantage for either worker configuration.

📊 Evidence: [two-worker reliability](benchmarks/README.md#two-worker-reliability)

### Fault injection during an active request

The following were separate one-request runs, not part of the 100-request total. Protocols:
[in-flight failover](docs/validation/inflight_failover_protocol.md) ·
[public finalisation](docs/validation/public_inflight_finalization.md).
Evidence: [in-flight faults](benchmarks/README.md#in-flight-faults).

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "activationBkgColor": "#e0f2fe", "labelBoxBkgColor": "#e0f2fe", "labelBoxBorderColor": "#0284c7", "labelTextColor": "#0c4a6e", "loopTextColor": "#0c4a6e"}}}%%
sequenceDiagram
    actor C as Client
    participant G as Gateway
    participant A as llama-9931
    participant B as llama-9932

    rect rgba(16,185,129,0.10)
        Note over C,B: Non-streaming · fault absorbed
        C->>G: POST (stream=false)
        G->>A: attempt 1
        A--xG: worker interrupted
        G->>B: attempt 2
        B-->>G: 128 completion tokens
        G-->>C: HTTP 200, complete response
    end

    rect rgba(234,179,8,0.12)
        Note over C,B: Streaming · fault surfaced in-band
        C->>G: POST (stream=true)
        G->>A: attempt 1
        A-->>G: content chunks
        G-->>C: HTTP 200, first chunk at 192 ms, 82 content chunks
        A--xG: worker interrupted
        G-->>C: inference_provider_error, then [DONE]
        Note over G,B: no attempt on llama-9932, no replay of partial output
    end
```

| Mode | What the client received | What the gateway did |
|---|---|---|
| Non-streaming | HTTP 200 with a completed response | One client POST produced two worker attempts. The attempt on `llama-9931` failed and `llama-9932` returned 128 completion tokens. The gateway process stayed up and both workers recovered. |
| Streaming | First SSE content chunk in 192 ms; 82 content chunks, then `inference_provider_error` and `[DONE]` on the open HTTP 200 response | Recorded one failed attempt on `llama-9931` and no attempt on `llama-9932` for this request. Both workers recovered; available capacity returned to four slots. |

<details>
<summary><strong>Reproduce the streaming checks</strong></summary>

<br/>

Regression tests for a clean stream, an interrupted stream with partial content, and the ordering of
content and worker failure in saved evidence:

```powershell
python -m pytest -q `
    tests/test_streaming_metadata_api.py::test_streaming_with_metadata_preserves_content_usage_and_finish_reason `
    tests/test_streaming_failure_contract.py `
    tests/test_finalize_stream_interruption.py
```

Replay the audit of the [saved run](benchmarks/inflight-faults/streaming) offline. This checks the client
frames against the native task record and before/after counters, and exits with code zero when the
contract holds:

```powershell
$run = '.\benchmarks\inflight-faults\streaming'
@'
from pathlib import Path
import sys
from scripts.finalize_stream_interruption import audit_saved_request

proof = audit_saved_request(Path(sys.argv[1]))
print("Request contract passed:", proof["request_contract_passed"])
print("SSE events:", proof["event_count"])
raise SystemExit(0 if proof["request_contract_passed"] else 1)
'@ | python - $run
```

This capture returns `True` and 84 SSE events (82 content fragments, one error and
one terminator). The run's final `result.json` records the separate recovery check for both workers.

</details>

### Single-worker gateway and native performance

Nine gateway runs used unique prompts, up to 64 completion tokens, 100 measured requests per run
and three repetitions per concurrency level. All 900 measured requests succeeded. Each value below
is the median of three run-level values. TTFT measures time to first content at the client.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"plotColorPalette": "#0284c7, #7c3aed", "titleColor": "#64748b", "xAxisLabelColor": "#64748b", "xAxisTitleColor": "#64748b", "yAxisLabelColor": "#64748b", "yAxisTitleColor": "#64748b", "xAxisLineColor": "#64748b", "yAxisLineColor": "#64748b", "xAxisTickColor": "#64748b", "yAxisTickColor": "#64748b", "backgroundColor": "transparent"}}}}%%
xychart-beta
    title "Single worker via gateway · completion tokens/s (median of 3 runs)"
    x-axis "Client concurrency" ["1", "2", "4"]
    y-axis "tokens/s" 0 --> 100
    bar [67.06, 82.24, 92.21]
    line [67.06, 82.24, 92.21]
```

| Client concurrency | Completion tokens/s | Client latency P50 | TTFT P50 |
|---|---:|---:|---:|
| 1 | 67.06 | 0.440 s | 71 ms |
| 2 | 82.24 | 0.755 s | 156 ms |
| 4 | 92.21 | 1.293 s | 183 ms |

Throughput rises with concurrency while per-request latency and TTFT grow with it.

📊 Evidence: [single worker through the gateway](benchmarks/README.md#single-worker-through-the-gateway)

| Native experiment | Finding |
|---|---|
| Prefill with prompt cache | A 268-token input reused 267 tokens; median prefill fell from 347–349 ms to about 13 ms across three repeats |
| Fixed-output decode (Windows Performance Recorder) | 79.71 tokens/s at concurrency 1 and 153.04 at 4; client P50 rose from 1.603 s to 3.344 s |

These experiments use different request paths and output lengths.
📊 Evidence: [native prefill](benchmarks/README.md#native-prefill) · [fixed-output decode](benchmarks/README.md#native-fixed-output-decode)
<br/>📄 [Inference profiling](docs/inference_profiling.md) · [Prefill protocol](docs/prefill_experiments.md) · [Execution trace](docs/performance/ARCSPOT_execution_trace_review_20261206.md)

<details>
<summary><strong>Earlier single-worker streaming benchmark and live probe</strong></summary>

<br/>

`scripts/benchmark.py`: 20 requests, concurrency 1, 32 max tokens, no warmup.
[Evidence](benchmarks/README.md#earlier-streaming-benchmark).

| Metric | P50 | P95 | P99 |
|---|---:|---:|---:|
| Total latency | 0.411 s | 0.440 s | 0.703 s |
| Time to first token | 0.021 s | 0.024 s | 0.106 s |
| Generation time | 0.391 s | 0.419 s | 0.598 s |

| Result | Value |
|---|---:|
| Successful / failed requests | 20 / 0 |
| Throughput | 2.33 requests/s |
| Completion tokens (server-reported usage, 100% coverage) | 640 |
| Completion tokens per second | 74.7 |

Time to first token is about 5% of total latency, so the end-to-end time is dominated by generation.
With only 20 samples, the upper percentiles are sensitive to individual requests; use `--warmup` when
measuring steady-state performance.

**Earlier live probe** (27 requests): 0 failures, average latency 0.551 s (min 0.484 s, max 0.828 s),
56 prompt and 40 completion tokens per request, 1,080 tokens generated. The probe only prints a summary, so it has no raw data.

</details>

### Tuning the worker

Eight tuning experiments on the GTX 1050. The largest effects:

| Change | Effect |
|---|---|
| KV context from 2,048 to 4,096 tokens | 648-token prompts at concurrency 4 went from 0 / 120 to 120 / 120 successful requests |
| Prompt cache, with repeated prompts | 1.04 → 3.24 and 3.37 requests/s |
| Load kept at 3.5 instead of 3.75 requests/s | P95 latency 0.560 s instead of 1.380 s; 720 / 720 requests succeeded in a longer run |
| GPU instead of CPU | Decode 1.95× and prefill 4.7× faster |

Micro-batch size, continuous batching and thread count gave no useful gain.
📄 [Tuning review: every result, the reasons and the limits](docs/performance/tuning.md)
· [raw data](benchmarks/README.md#tuning-experiments)

### In-process C++ baseline

[`benchmarks/native`](benchmarks/native/README.md) is a C++17 benchmark that links llama.cpp directly. It measures
prefill and generation throughput, TTFT, inter-token latency and memory across prompt lengths, parallel
sequences, batch sizes and KV cache types. The same load was then sent through `llama-server` and the gateway.

This run used a shared 4-vCPU cloud VM **without a GPU**, so its numbers do not compare with the GTX 1050
results above. Each value is the median of three rounds with 104 prompt and 64 output tokens:

| Concurrency | Layer | Runs | Output tokens/s | TTFT P50 | Time per output token P50 |
|---:|---|---:|---:|---:|---:|
| 1 | in-process | 3 | 40.6 | 359 ms | 19.7 ms |
| 1 | llama-server | 3 | 37.4 | 418 ms | 20.5 ms |
| 1 | gateway | 3 | 37.1 | 365 ms | 20.9 ms |
| 4 | in-process | 3 | 71.4 | 1467 ms | 34.7 ms |
| 4 | llama-server | 3 | 69.4 | 1255 ms | 38.2 ms |
| 4 | gateway | 3 | 65.6 | 1072 ms | 41.6 ms |

The VM's noise is larger than the gateway's own cost, which is why the TTFT order is not meaningful.
[Method, raw data and how to repeat it](benchmarks/native/README.md).

**Behaviour under stress (mock provider).** Twenty simultaneous requests against four execution
slots and a queue of ten returned 14 successes and 6 immediate `503`s. A pool with one unreachable
worker routed every request to the healthy one. Both match the
[failure matrix](#5-request-lifecycle-and-failure-behaviour).
📊 Evidence for the overload split: [raw data and commands](benchmarks/README.md#overload-with-the-mock-provider).

> [!NOTE]
> These are functional validations and single-host measurements. They are **not** a standardised
> benchmark or a production load test, and they do not isolate gateway overhead from engine time.

## 14. Testing and CI

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

| Fact | Value |
|---|---|
| Tests at revision `a88dcda` | **1,638**, all passing (≈ 50 s on Python 3.13, Linux) |
| Test modules | 87 |
| Test code vs application code | ≈ 34.1k lines of tests for ≈ 10.4k lines in `app/` |
| CI matrix | `ubuntu-latest` and `windows-latest` × Python 3.11, 3.12, 3.13 ([workflow](.github/workflows/ci.yml)) |
| C++ benchmark in CI | Build, unit tests and a run with a tiny random-weight model on Ubuntu and Windows ([workflow](.github/workflows/native-benchmark.yml)) |
| Kubernetes in CI | Deployment to a new kind cluster, then shared limits, a rolling restart under load and a Redis outage ([workflow](.github/workflows/kubernetes.yml)) |
| External services needed by the Python tests | None: the mock provider, HTTP fakes and an in-memory Redis cover every path |

| Area | What is covered |
|---|---|
| Configuration and registries | Worker pool config validation, model registry, provider registry |
| Worker lifecycle and discovery | Manager, runtime, discovery leases, registrar, reconciler, revocation, cancellation during transitions, startup failure |
| Reliability | Health monitor, circuit breaker, performance tracking, recovery, half-open concurrency |
| Providers | llama.cpp, Ollama, provider contract, native tokenizer, timeouts, transport security |
| Routing and orchestration | Selection, capacity, token-aware routing, failover, model routing, global admission with pools, worker capacity shared through Redis |
| Admin and security | Admin API, endpoint policy, schemas, OpenAPI, token checks, stale deletes, public diagnostics exposure |
| API and streaming | Endpoints, streaming metadata, failure contract and cancellation, request cancellation, non-streaming metrics |
| Admission and client limits | Queue, timeout, rejection, token bucket, API keys, daily token quota, limits shared through Redis and its outages, API behaviour |
| Tooling and experiments | Benchmark, analysis and comparison scripts, profiling runners, finalisers, the vLLM kit against a simulated server |
| Published evidence and setup | Benchmark numbers recomputed from the raw data, no local paths in published files or launchers |
| Resource monitoring | Collectors, process registry, monitor, metric publisher |

Regression tests encode previously found failure scenarios (cancellation during registration,
repeated cancellation of a monitor, circuit breaker abandon) so the invariants stay protected.

## 15. Engineering decisions

| Decision | Why | Record |
|---|---|:---:|
| Explicit leases and permits for every reservation | Capacity must be recoverable after any cancellation | [ADR 0001](docs/adr/0001-leases-with-shielded-release.md) |
| Generation tokens on state transitions and registrations | Late events must not overwrite newer state | [ADR 0002](docs/adr/0002-generation-tokens-for-stale-events.md) |
| Stop flag in addition to task cancellation | Shutdown must not depend on every callee propagating `CancelledError` | [ADR 0003](docs/adr/0003-explicit-stop-flag-for-background-loops.md) |
| Shared client limits fall back to local ones when Redis fails | An optional component must not become a single point of failure | [ADR 0004](docs/adr/0004-shared-client-limits-in-redis.md) |
| Shared worker capacity uses expiring leases on top of the local count | A crashed gateway must give its slots back, and a Redis outage must leave the local limits in force | [ADR 0005](docs/adr/0005-shared-worker-capacity-in-redis.md) |
| Cheap rejections before capacity reservation | Overload should cost as little as possible | |
| Latency enters routing only after a minimum history | Avoids steering traffic on statistically meaningless samples | |
| Health first, then load, then latency | A fast worker that is degraded must not beat a healthy one | |
| Reject instead of queueing when no worker has capacity | Queueing behind an unavailable pool only converts overload into timeouts | |
| Retry a stream before its first content, never after | Replaying a stream would duplicate or contradict text the reader already saw | |
| Native tokenizer for token budgets | A Python estimate would drift from what the engine actually allocates | |
| Admin plane fails closed | A missing setting must disable a capability, not open it | |
| Provider abstraction with a deterministic mock | The whole stack is testable, and demonstrable, without a model | |
| Strict configuration validation | Misconfiguration should fail at startup with a precise message | |

---

# Part V · Reference

## 16. Project structure

```text
arcspot-ai-infrastructure/
├── app/
│   ├── main.py                      gateway routes and lifecycle
│   ├── chat/                        request pipeline: service, routing, completion, streaming, metrics
│   ├── schemas.py                   OpenAI-compatible request and response models
│   ├── admission.py                 concurrency limit and bounded FIFO queue
│   ├── api_keys.py                  API key configuration and authentication
│   ├── rate_limit.py                token bucket with LRU client table
│   ├── token_quota.py               daily token accounting per API key
│   ├── coordination.py              client limits and worker capacity shared through Redis
│   ├── model_registry.py            aliases, deployments, capabilities
│   ├── orchestration.py             worker selection, token demand, leases
│   ├── token_budget.py              per-worker token reservations
│   ├── worker_manager.py            registration, draining, shutdown
│   ├── worker_runtime.py            per-worker lifecycle
│   ├── worker_health.py             health monitor
│   ├── circuit_breaker.py           circuit breaker with generation-stamped permits
│   ├── worker_performance.py        EWMA latency and failure statistics
│   ├── worker_discovery.py          leases and generations
│   ├── worker_discovery_monitor.py  reconciler
│   ├── dynamic_worker_registrar.py  registration with rollback
│   ├── worker_config.py             strict config validation
│   ├── admin/                       router, security, endpoint policy, schemas
│   ├── providers/                   base, registry, mock, llama_cpp, ollama
│   └── resource_monitoring/         collectors, models, monitor, process registry
├── tests/                           regression suite (87 modules)
├── scripts/                         benchmarks, stream contract tools, fault experiments, profiling, Windows launchers
├── benchmarks/                      raw benchmark data behind the README numbers
│   ├── native/                      C++ benchmark that links llama.cpp, with its results
│   └── vllm/                        test kit for vLLM on two rented GPUs (no results yet)
├── examples/stream_capture/         example SSE traces (complete, partial error) for the offline checker
├── observability/                   prometheus.yml, alert rules, Grafana provisioning, docker/ for Compose
├── monitoring/grafana/              earlier dashboard exports
├── docs/
│   ├── index.html                   engineering write-up (GitHub Pages)
│   ├── adr/                         architecture decision records
│   ├── assets/                      diagrams used in this README
│   ├── validation/                  fault experiment protocols
│   ├── performance/                 native execution trace analysis
│   └── history/                     sprint notes
├── deploy/kubernetes/               Kustomize manifests: two gateways (mock) and Redis
├── .github/workflows/               Python tests; C++ benchmark build; Kubernetes test on a kind cluster
├── compose.yaml                     gateway (mock), Prometheus and Grafana
├── compose.multi-gateway.yaml       second gateway and Redis
├── Dockerfile                       gateway image
├── LICENSE                          MIT
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── pytest.ini
```

## 17. Documentation map

| Document | What it covers |
|---|---|
| [Engineering write-up](https://arcspots.github.io/arcspot-ai-infrastructure/) | The story of the experiments: worker loss, streaming errors, a blank dashboard and a CI failure in the fixture |
| [ADR 0001](docs/adr/0001-leases-with-shielded-release.md) | Explicit leases with shielded release |
| [ADR 0002](docs/adr/0002-generation-tokens-for-stale-events.md) | Generation tokens for stale events |
| [ADR 0003](docs/adr/0003-explicit-stop-flag-for-background-loops.md) | Explicit stop flag for background loops |
| [ADR 0004](docs/adr/0004-shared-client-limits-in-redis.md) | Shared client limits in Redis |
| [ADR 0005](docs/adr/0005-shared-worker-capacity-in-redis.md) | Shared worker capacity in Redis |
| [In-flight failover protocol](docs/validation/inflight_failover_protocol.md) | How the non-streaming retry experiment is run |
| [Public in-flight finalisation](docs/validation/public_inflight_finalization.md) | Finalising saved evidence with public endpoints only |
| [Shared worker capacity](docs/validation/shared_worker_capacity.md) | Two gateway processes and one worker, with and without shared capacity |
| [Kubernetes guide](deploy/kubernetes/README.md) | Running, configuring and testing the gateway on a cluster |
| [Benchmark evidence](benchmarks/README.md) | Raw data and source script of each performance number |
| [Inference profiling](docs/inference_profiling.md) | Benchmark runner with telemetry and comparisons |
| [Native C++ benchmark](benchmarks/native/README.md) | In-process llama.cpp measurements, raw data and comparison with the gateway |
| [Tuning review](docs/performance/tuning.md) | What was tuned on the GPU worker, how much it changed and why |
| [vLLM two-GPU test kit](benchmarks/vllm/README.md) | How to rent two GPUs, run the comparison and shut the machine down; no results yet |
| [Prefill experiments](docs/prefill_experiments.md) | Prompt-cache prefill comparison |
| [Execution trace review](docs/performance/ARCSPOT_execution_trace_review_20261206.md) | Native decode trace analysis |
| [Language conventions](docs/language_conventions.md) | Wording rules and compatibility contracts |

## 18. Known limitations

Apart from optional shared client limits, ARCSPOT is a single-process system. These are known gaps, not hidden ones:

| Area | Limitation |
|---|---|
| **Authentication** | API keys are optional and off by default; without them, keep the gateway on loopback or behind a trusted access layer. Adding or revoking a key needs a restart. All keys see the same models and share admission and worker capacity, so this is not tenant isolation. |
| **Client limits** | Without API keys, rate limiting is keyed by the connection address, so all clients behind a reverse proxy share one limit. Without Redis, daily token usage is in memory and restarting the gateway resets it. Requests without provider-reported usage are charged by estimate, and a prompt longer than its estimate can take a key slightly past its limit. |
| **State** | In memory and single process, except client limits and, when enabled, worker capacity, which can be shared through Redis. Gateways do not coordinate admission, health, circuit breakers or dynamic registrations. While Redis is down, a client can use up to its limit on each gateway, and each gateway can use a whole worker. Routing prefers the worker that is least loaded by this gateway, not overall. |
| **Streaming** | No replay or resume once content was sent. A mid-stream provider error is reported as an SSE error event; the partial completion remains incomplete. |
| **Capacity** | Admission and worker capacity are configured separately and must be kept consistent by hand. |
| **Routing** | The windowed failure rate has no minimum sample size: on a quiet worker a single failure can count as a 100% rate, which at most doubles its score, until the window passes or more attempts dilute it. |
| **Dynamic registration** | Admin registration supports `llama_cpp` workers with one model each. HTTP heartbeats use the shared admin token, so a worker that renews its own lease holds full admin access; there are no per-worker credentials. |
| **API surface** | Chat completions only. `max_tokens` is capped at 512, and parameters such as `top_p` or `tools` are accepted and ignored. |
| **Scale of validation** | One host with small models; no multi-node, GPU-aware or tenant-isolation testing. The vLLM two-GPU comparison has not run yet, so it has no results. The Kubernetes setup is tested on a single-node cluster with the mock provider only. Ollama is implemented and unit-tested but was not part of the live validation. |

## 19. Roadmap

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    subgraph DONE["✅ Delivered"]
        direction TB
        d1["Gateway<br/>OpenAI API · SSE · API keys · admission"]
        d2["Routing<br/>health · tokens · failover · circuit breaker"]
        d3["Workers<br/>discovery · heartbeat · rollback · admin API"]
        d4["Operations<br/>metrics · alerts · Compose · Kubernetes"]
        d5["Several gateways<br/>client limits and worker capacity in Redis"]
        d6["Evidence<br/>fault runs · raw data · C++ benchmark"]
        d1 ~~~ d2 ~~~ d3 ~~~ d4 ~~~ d5 ~~~ d6
    end
    subgraph NEXT["🎯 Next"]
        direction TB
        n1["Shared registrations<br/>and multi-node validation"]
        n2["vLLM on two GPUs<br/>kit ready, not yet run"]
        n1 ~~~ n2
    end
    subgraph LATER["🔭 Later"]
        direction TB
        l1["GPU-aware scheduling"]
        l2["Tenant isolation · hardening"]
        l1 ~~~ l2
    end
    DONE --> NEXT --> LATER

    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef next fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef later fill:#f1f5f9,stroke:#64748b,color:#334155
    class d1,d2,d3,d4,d5,d6 done
    class n1,n2 next
    class l1,l2 later
```

- [x] Gateway with OpenAI-compatible chat completions and streaming
- [x] Admission control and token-bucket rate limiting
- [x] Model registry with capability matching
- [x] Health-aware, latency-aware routing with failover
- [x] Token-aware routing with native prompt token counting
- [x] Per-worker health monitoring and circuit breaking
- [x] Lease-based discovery, dynamic registration, rollback and reconciliation
- [x] Fail-closed administrative HTTP endpoints for worker registration and removal
- [x] Prometheus metrics, Grafana dashboard, alert rules and per-request diagnostics
- [x] CI workflow for Ubuntu and Windows on Python 3.11, 3.12 and 3.13
- [x] Validate distribution, health-based isolation and recovery with two local workers
- [x] Validate in-flight non-streaming retry and client-visible SSE interruption
- [x] Reference offline SSE client check with a bundled complete-stream example
- [x] Bundle a partial-error example so both terminal outcomes run from a fresh checkout
- [x] Retry a stream on another worker when it fails before the first content chunk
- [x] Service layer extracted from the chat completions handler
- [x] HTTP heartbeat endpoint for worker lease renewal
- [x] Windowed failure rate in routing
- [x] API-key authentication with per-key rate and daily token limits
- [x] Docker Compose stack (gateway, Prometheus, Grafana)
- [x] Distributed coordination: client limits shared between gateways through Redis
- [x] Distributed coordination: worker capacity shared between gateways
- [x] Raw benchmark data published, with the README numbers recomputed in CI
- [x] C++ benchmark linked to llama.cpp, compared with the gateway path
- [x] Kubernetes manifests for two gateways, tested on a kind cluster in CI
- [ ] vLLM on two GPUs: one GPU, two replicas and tensor parallelism (test kit ready, not yet run)
- [ ] Distributed coordination: dynamic registrations shared between gateways, and multi-node validation
- [ ] GPU-aware scheduling and capacity management
- [ ] Tenant isolation and production hardening

> [!TIP]
> **Next milestone: shared worker capacity.** Gateways can share client limits, but two of them that use the same
> worker do not see each other's requests, so its slots and token budget have to be divided by hand.

## License

[MIT](LICENSE)

---

<div align="center">

**ARCSPOT** · engineering the infrastructure behind AI inference

<sub>Built with FastAPI · asyncio · C++17 · llama.cpp · Redis · Prometheus · Grafana</sub>

</div>
