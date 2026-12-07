<div align="center">

# ARCSPOT AI Infrastructure

### The reliability layer between your application and your model server

An OpenAI-compatible inference gateway with admission control, health-aware routing, circuit breaking,
worker lifecycle management and built-in observability. Written in asynchronous Python and designed around failure.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-412991?logo=openai&logoColor=white)
![llama.cpp](https://img.shields.io/badge/backend-llama.cpp-0f172a)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/dashboards-Grafana-F46800?logo=grafana&logoColor=white)
![Status](https://img.shields.io/badge/status-active%20development-orange)

[Architecture](#3-architecture) ·
[Failure behaviour](#4-request-lifecycle-and-failure-behaviour) ·
[Quickstart](#9-quickstart) ·
[Validation](#10-validation-and-performance) ·
[Limitations](#14-known-limitations) ·
[Roadmap](#15-roadmap)

<br/>

<img src="docs/assets/arcspot-architecture.svg" alt="ARCSPOT system architecture: clients, the gateway pipeline, the worker pool with per-worker circuit breakers and health monitors, inference backends, the control plane and the observability stack" width="100%"/>

</div>

> [!NOTE]
> **Project status.** ARCSPOT has been validated with two real `llama.cpp` workers on one Windows host.
> The gateway routed around an unavailable worker, retried an interrupted non-streaming request, and
> reported an interrupted stream to the client without replaying it. It is **not** a managed production
> service: gateway state lives in one process, and cross-host operation has not been validated.
> See [results](#10-validation-and-performance), [limitations](#14-known-limitations) and the [roadmap](#15-roadmap).

### At a glance

| | Result | Context |
|---|---:|---|
| Two-worker reliability run | **100 / 100** requests | distribution → isolation → recovery, 6,400 completion tokens |
| Unhealthy detection | **7.18 s** | from worker stop to first unhealthy report (includes polling interval) |
| Recovery | **3.63 s** | from relaunch to first routable report |
| Single-worker gateway runs | **900 / 900** requests | 3 concurrency levels × 3 repetitions × 100 requests |
| Mid-request non-streaming fault | **HTTP 200** | one client POST, two worker attempts, transparent retry |
| Mid-stream fault | **SSE error + `[DONE]`** | partial output never replayed, capacity fully released |

---

## Contents

1. [Why this exists](#1-why-this-exists)
2. [Highlights](#2-highlights)
3. [Architecture](#3-architecture)
4. [Request lifecycle and failure behaviour](#4-request-lifecycle-and-failure-behaviour)
5. [Design deep dives](#5-design-deep-dives)
6. [Observability](#6-observability)
7. [API reference](#7-api-reference)
8. [Configuration](#8-configuration)
9. [Quickstart](#9-quickstart)
10. [Validation and performance](#10-validation-and-performance)
11. [Testing](#11-testing)
12. [Engineering decisions](#12-engineering-decisions)
13. [Project structure](#13-project-structure)
14. [Known limitations](#14-known-limitations)
15. [Roadmap](#15-roadmap)

---

## 1. Why this exists

Starting a model server is the easy part. Running it as a **service** raises a different set of
questions, and the inference engine answers none of them:

| Question | How ARCSPOT answers it |
|---|---|
| What happens when 200 requests arrive and the backend can serve 4? | **Admission control**: bounded concurrency, a bounded queue, a queue timeout and explicit `503` rejection with `Retry-After`. |
| Which worker should take this request? | **Health-aware routing** over healthy workers with free capacity, ranked by latency, load and failure history. |
| What if a worker fails halfway through a request? | A non-streaming request can retry on another worker. An open stream reports an SSE error without replaying partial output. |
| How do we stop hammering a worker that keeps failing? | A per-worker **circuit breaker** with a single recovery probe. |
| How do workers join and leave without corrupting state? | **Leases, generations and shielded rollback** for registration, draining and shutdown. |
| What happens when a client disconnects mid-generation? | The attempt is recorded as `cancelled`, **not** as a worker failure, and every reservation is released. |
| How do we know what is going on? | Prometheus metrics, per-request timing breakdowns, a Grafana dashboard and alert rules. |

ARCSPOT explores that layer as a set of small, independently tested components rather than a
single proxy function.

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

**🧩 Pluggable providers**<br/>
One interface (`generate`, `complete`, `health_check`, `aclose`) with `mock`, `llama.cpp` and `Ollama` implementations. `llama.cpp` is the validated real-inference path.

</td>
<td valign="top">

**⚖️ Multi-worker pools**<br/>
Several workers can serve the same public model alias, each with its own capacity, health monitor and circuit breaker.

</td>
</tr>
<tr>
<td valign="top">

**📈 Observable by default**<br/>
Prometheus metrics, health and performance endpoints, structured per-request diagnostics, a provisioned Grafana dashboard and alert rules.

</td>
<td valign="top">

**🧪 Tested failure paths**<br/>
The regression suite covers routing, provider errors, cancellation, lifecycle races and capacity release. The single-host validation used two real workers.

</td>
</tr>
</table>

## 3. Architecture

The diagram at the top of this page is the system view. The one below follows a single request through the
data plane and shows where each rejection happens.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "fontSize": "14px", "lineColor": "#64748b", "primaryColor": "#e0f2fe", "primaryTextColor": "#0f172a", "primaryBorderColor": "#0284c7", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    client(["👤 Client<br/>OpenAI SDK · curl"])

    subgraph GW["API Gateway · FastAPI"]
        direction TB
        reg["① Model registry<br/>alias → deployments"]
        rl["② Rate limiter<br/>token bucket per client"]
        adm["③ Admission control<br/>slots + bounded queue"]
        orch["④ Orchestrator<br/>health-aware worker lease"]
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

    reg -. unknown alias .-> e404["404"]
    reg -. no capable deployment .-> e503a["503 · Retry-After 1"]
    rl -. bucket empty .-> e429["429 · Retry-After"]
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
    class e404,e503a,e429,e503b,e503c reject
    class client actor
```

Workers can also join and leave at runtime through lease-based discovery:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    admin(["🔐 Admin API<br/>POST / DELETE /admin/workers"])
    disc["Worker discovery<br/>lease · generation · heartbeat"]
    regr["Dynamic registrar<br/>validate · register · rollback"]
    wm["Worker manager<br/>register · drain · shutdown"]
    mr["Model registry<br/>deployments"]
    rec(["⏱ Reconciler<br/>every 5 s"])

    admin --> regr
    regr <-->|lease + generation| disc
    regr --> wm
    regr --> mr
    rec -. expired leases .-> disc
    rec -. orphan recovery .-> regr

    classDef ctl fill:#f1f5f9,stroke:#475569,color:#0f172a
    classDef key fill:#ecfdf5,stroke:#059669,color:#064e3b
    class disc,wm,mr ctl
    class regr key
    class admin,rec ctl
```

### Component map

| Layer | Component | Module | Responsibility |
|---|---|---|---|
| **Edge** | API gateway | [`app/main.py`](app/main.py) | Routes, request pipeline, SSE streaming, application lifecycle |
| | Rate limiting | [`app/rate_limit.py`](app/rate_limit.py) | Token bucket per client |
| | Admission control | [`app/admission.py`](app/admission.py) | Concurrency limit, bounded queue, explicit leases |
| **Routing** | Model registry | [`app/model_registry.py`](app/model_registry.py) | Model alias to deployments, capability matching |
| | Orchestrator | [`app/orchestration.py`](app/orchestration.py) | Worker selection, capacity tracking, worker leases |
| | Token budget | [`app/token_budget.py`](app/token_budget.py) | Per-worker token reservations |
| **Worker** | Worker runtime | [`app/worker_runtime.py`](app/worker_runtime.py) | Per-worker lifecycle state machine |
| | Health monitor | [`app/worker_health.py`](app/worker_health.py) | Periodic provider health checks |
| | Circuit breaker | [`app/circuit_breaker.py`](app/circuit_breaker.py) | `CLOSED` / `OPEN` / `HALF_OPEN` with execution permits |
| | Performance tracker | [`app/worker_performance.py`](app/worker_performance.py) | EWMA latency, success and failure counters |
| | Providers | [`app/providers/`](app/providers) | `mock`, `llama_cpp`, `ollama` behind one interface |
| **Control plane** | Worker manager | [`app/worker_manager.py`](app/worker_manager.py) | Registration, draining, removal, safe shutdown |
| | Discovery | [`app/worker_discovery.py`](app/worker_discovery.py) | Lease-based registration with generations |
| | Registrar | [`app/dynamic_worker_registrar.py`](app/dynamic_worker_registrar.py) | Discovered worker to managed worker, with rollback |
| | Reconciler | [`app/worker_discovery_monitor.py`](app/worker_discovery_monitor.py) | Expired-lease cleanup and orphan recovery |
| **Ops** | Resource monitoring | [`app/resource_monitoring/`](app/resource_monitoring) | CPU, memory and process sampling |

## 4. Request lifecycle and failure behaviour

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "signalTextColor": "#64748b", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "activationBkgColor": "#e0f2fe", "labelBoxBkgColor": "#e0f2fe", "labelBoxBorderColor": "#0284c7", "labelTextColor": "#0c4a6e", "loopTextColor": "#0c4a6e", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "sequenceNumberColor": "#ffffff"}}}%%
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
        G->>G: resolve model alias and capabilities
        G->>G: token-bucket rate limit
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
        Note over G,B: Phase 3 · routing
        loop until a worker accepts
            G->>O: acquire(model, exclude = failed workers)
            O-->>G: worker lease (healthy, free slot)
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
        else provider error, non-streaming
            G->>B: permit.failure()
            G->>O: release lease and exclude worker
            Note over G,O: retry on the next eligible worker, 502 when none is left
        else provider error, streaming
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

The order is deliberate: everything cheap and rejectable (model lookup, rate limit, admission)
happens before anything that reserves scarce capacity.

### Failure matrix

| | Condition | Behaviour | Response |
|---|---|---|---|
| 🟥 | Unknown model alias | Rejected before any capacity is reserved | `404` |
| 🟥 | No deployment declares the requested capabilities | Rejected | `503` + `Retry-After: 1` |
| 🟧 | Client exceeded its rate limit | Rejected | `429` + `Retry-After` |
| 🟧 | Admission queue full, or queue wait timed out | Rejected explicitly | `503` + `Retry-After: 1` |
| 🟧 | No healthy worker has free capacity | Not queued; rejected | `503` + `Retry-After` (shortest open-circuit recovery, or 1) |
| 🟩 | Worker's circuit is open | Worker skipped, next candidate tried | transparent to the client |
| 🟩 | Provider error, **non-streaming** | Failure counted, worker excluded, request retried on another worker | `502` only when no other worker is left |
| 🟨 | Provider error, **streaming** | Headers are already sent, so the error is emitted as an SSE event followed by `[DONE]`; no failover | `200` + `data: {"error": {"type": "inference_provider_error", ...}}` |
| ⬜ | Client disconnects or the request is cancelled | Recorded as `cancelled`; the breaker permit is **abandoned**, not failed; all leases released | n/a |
| 🟩 | Worker removed or re-registered while the request waited | Deployment is revalidated after the worker lease is granted | transparent to the client |

<sub>🟥 rejected before reservation · 🟧 rejected for capacity · 🟩 absorbed by the gateway · 🟨 surfaced in-band to the client · ⬜ cancelled</sub>

Successful responses carry an `X-Request-ID` header, and the same identifier appears in the completion
`id` (`chatcmpl-<request id>`).

## 5. Design deep dives

### 5.1 Admission control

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
- Slots are represented by **explicit leases**. Releasing a lease runs in its own shielded task and
  is idempotent, so cancelling a request in the middle of a release cannot leak a slot (ADR 0001).

Observed with the mock provider (global limit 4, queue 10, two workers with 2 slots each):
**20 simultaneous requests produced exactly 14 successful responses and 6 immediate `503`s with
`Retry-After: 1`**: four executing, ten queued and the rest rejected.

> [!IMPORTANT]
> **Capacity planning rule.** Admission is global; worker capacity is per worker. A request that
> passes admission but finds no worker with a free slot is rejected, not queued. Keep
> `ARCSPOT_MAX_CONCURRENCY` close to the sum of the workers' `max_concurrency`.

### 5.2 Health-aware routing

[`app/orchestration.py`](app/orchestration.py) selects a worker in four steps, inside one lock so two
requests can never claim the same slot:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    all["all workers<br/>for the alias"] --> f1{"1 · eligible?<br/>HEALTHY or DEGRADED<br/>not excluded<br/>free slot"}
    f1 -- none --> no["503 · Retry-After"]
    f1 --> f2["2 · health tier<br/>HEALTHY beats DEGRADED"]
    f2 --> f3{"3 · every candidate<br/>has minimum history?"}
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
   the requested model alias and have `active_requests < max_concurrency`.
2. **Health first.** `HEALTHY` candidates always win over `DEGRADED` ones.
3. **Cold start.** Until *every* candidate has at least a minimum number of successful executions,
   the least-utilised worker is chosen (ties broken by active requests, then worker id). Routing on
   a handful of samples would be noise.
4. **Warm routing.** Once all candidates have history, the lowest adjusted latency wins:

```text
score = ewma_latency × (1 + utilisation) × (1 + failure_rate)
```

| Term | Definition |
|---|---|
| `ewma_latency` | Exponentially weighted moving average (`alpha = 0.2`) of successful executions |
| `failure_rate` | `failed / attempts` |
| `utilisation` | `active_requests / max_concurrency`; with a token budget, the greater of that and `reserved_tokens / token_capacity` |

Observed with a two-worker mock pool: eight concurrent requests were split four and four, and with
one worker unreachable every request was served by the healthy one while
`/v1/models/{id}/availability` reported `healthy: 1, unhealthy: 1`.

### 5.3 Health monitoring and circuit breaking

Two independent mechanisms watch each worker. They answer different questions.

<table>
<tr>
<th width="50%">Health monitor · <em>is the worker reachable and fast?</em></th>
<th width="50%">Circuit breaker · <em>are real requests failing?</em></th>
</tr>
<tr>
<td valign="top">

Runs `health_check()` every `health_interval_seconds` ([`app/worker_health.py`](app/worker_health.py)).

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

</td>
<td valign="top">

Reacts to inference outcomes, not probes ([`app/circuit_breaker.py`](app/circuit_breaker.py)).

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

</td>
</tr>
</table>

Details that matter:

- **Single probe.** In `HALF_OPEN` exactly one request tests recovery; all others are rejected.
- **Generation-stamped permits.** A permit remembers the state generation it was issued in. If the
  circuit changed state while the request ran, the late result is ignored, so a slow success from
  before an outage cannot close a circuit that has just opened (ADR 0002).
- **Three outcomes, not two.** `success`, `failure` and `abandon`. A client that gives up is not
  evidence that the worker is broken.
- **Metrics never break requests.** Metric update failures are swallowed on the hot path.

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

### 5.4 Worker lifecycle and dynamic registration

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
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "labelBoxBkgColor": "#fee2e2", "labelBoxBorderColor": "#dc2626", "labelTextColor": "#7f1d1d", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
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
of replacing it. A reconciler runs every 5 seconds, removes workers whose lease expired and recovers
orphaned registrations.

### 5.5 Cancellation safety

In `asyncio`, any `await` can be cancelled: client disconnects, timeouts and shutdown all do it. Most
resource leaks in async services are cancellations landing at the wrong moment. ARCSPOT applies three
rules everywhere:

| # | Rule | Guards against |
|---|---|---|
| 1 | Reservations are **explicit leases or permits**, never implicit | capacity that cannot be traced back to an owner |
| 2 | Releases are **shielded and idempotent** | a cancellation interrupting the release itself |
| 3 | Stale events are discarded by **generation**, not trusted by arrival | late results overwriting newer state |

Long-running loops also stop through an explicit flag in addition to task cancellation. A provider
that swallows `CancelledError` would otherwise keep a loop alive on Python 3.12+, where `wait_for`
no longer runs the awaited call in an inner task (ADR 0003). This is the reason the CI
matrix covers 3.11, 3.12 and 3.13.

## 6. Observability

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    subgraph GW["Gateway process"]
        m["/metrics<br/>arcspot_*"]
        h["/health · /workers/*<br/>/v1/models/{id}/availability"]
        log["structured log<br/>one line per request"]
    end
    prom[("Prometheus<br/>scrape + alert rules")]
    graf["Grafana<br/>provisioned dashboard"]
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

| Endpoint | Purpose |
|---|---|
| `GET /health` | Gateway liveness, service name and version |
| `GET /workers/health` | Per-worker health, circuit breaker state and runtime state |
| `GET /workers/performance` | Per-worker attempts, successes, failures, EWMA latency |
| `GET /v1/models/{id}/availability` | Healthy, degraded and unhealthy deployments, free capacity, routable workers |
| `GET /metrics` | Prometheus exposition |

### Metrics

Selected metrics, all prefixed `arcspot_`:

| Area | Metrics |
|---|---|
| Gateway | `http_requests_total`, `http_request_duration_seconds` |
| Admission | `inference_active_requests`, `inference_waiting_requests`, `inference_queue_wait_seconds`, `inference_queue_rejected_total`, `inference_queue_timeouts_total`, `rate_limit_rejected_total` |
| Inference | `inference_outcomes_total`, `time_to_first_chunk_seconds`, `stream_chunks_total`, `stream_chunk_interarrival_seconds`, `generation_duration_seconds`, `generation_tokens_total`, `generation_tokens_per_second`, `provider_generation_*` |
| Routing | `worker_routing_decisions_total`, `worker_routing_duration_seconds`, `worker_routing_unavailable_total`, `worker_active_requests`, `worker_available_capacity`, `worker_max_concurrency`, `worker_utilization_ratio` |
| Worker performance | `worker_inference_attempts_total`, `worker_inference_executions_total`, `worker_inference_latency_seconds`, `worker_inference_latency_ewma_seconds`, `worker_inference_consecutive_failures` |
| Health | `worker_health_status`, `worker_health_checks_total`, `worker_health_latency_seconds`, `worker_health_consecutive_failures` |
| Circuit breaker | `circuit_breaker_state`, `circuit_breaker_transitions_total`, `circuit_breaker_rejected_total` |
| Token budget | `worker_token_capacity`, `worker_reserved_tokens`, `worker_available_tokens`, `worker_token_utilization_ratio`, `token_budget_rejections_total` |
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

### Dashboard and alerts

[`observability/`](observability) contains the Prometheus scrape config, alert rules and a provisioned
Grafana dashboard for request rate, P95 latency, tokens per second, worker utilisation,
health, queue rejections, rate limiting and circuit breaker state.

| Alert | Severity | Fires when |
|---|---|---|
| `ArcspotGatewayDown` | 🔴 critical | the gateway target is down for 30 s |
| `ArcspotInferenceFailureRateHigh` | 🟠 warning | more than 5% of inferences fail (5 min window) for 2 min |
| `ArcspotRoutingLatencyHigh` | 🟠 warning | routing latency P95 exceeds 50 ms (5 min window) for 2 min |
| `ArcspotWorkerUtilizationHigh` | 🟠 warning | worker utilisation stays above 90% for 2 min |

The local [Prometheus configuration](observability/prometheus.yml) scrapes two jobs: `arcspot-gateway`
for port `8001` and `arcspot-gateway-experimental` for port `8002`. In Grafana, select the job and time
range for the experiment. Native benchmarks sent directly to llama.cpp bypass the gateway's inference counters.

## 7. API reference

| Method | Endpoint | Auth | Purpose |
|---|---|:---:|---|
| `POST` | `/v1/chat/completions` | | Chat completion, JSON or SSE streaming |
| `GET` | `/v1/models` | | List public model aliases |
| `GET` | `/v1/models/{model_id}/availability` | | Operational availability of a model |
| `GET` | `/workers/health` | 🔐 | Worker health |
| `GET` | `/workers/performance` | 🔐 | Worker performance |
| `GET` | `/admin/workers`, `/admin/workers/{worker_id}`, `/admin/deployments` | 🔐 | Inspect the worker pool and deployments |
| `POST` | `/admin/workers` | 🔐 | Register an allowlisted llama.cpp endpoint after health validation |
| `DELETE` | `/admin/workers/{worker_id}` | 🔐 | Begin draining a dynamically registered worker |
| `GET` | `/health` | | Gateway health |
| `GET` | `/metrics` | | Prometheus metrics |

<sub>🔐 requires the admin bearer token. See the [admin token setup](#two-workers-behind-one-alias).</sub>

Interactive documentation is served at `/docs`.

### Request fields

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | string | `arcspot-mock` | Public model alias |
| `messages` | list | required | At least one message |
| `stream` | bool | `false` | `true` returns Server-Sent Events |
| `max_tokens` | int | `24` | 1 to 512 |
| `temperature` | float | `0.0` | 0 to 2 |
| `request_id` | string | generated | Optional correlation id |

Unknown fields are ignored, not rejected.

### Examples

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

Any OpenAI client works by changing the base URL:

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

## 8. Configuration

Configuration comes from environment variables (a `.env` file is loaded if present). See
[`.env.example`](.env.example).

<details>
<summary><strong>Gateway and single-worker mode</strong> (24 variables)</summary>

<br/>

| Variable | Default | Meaning |
|---|---|---|
| `ARCSPOT_PROVIDER` | `mock` | The bundled `.env.example` selects `llama_cpp`. The registry also supports `ollama`. |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:9931/v1` | llama.cpp OpenAI-compatible endpoint |
| `LLAMA_CPP_MODEL` | `Qwen2.5-0.5B-Instruct` | Model name sent to the server |
| `LLAMA_CPP_TIMEOUT_SECONDS` | `180` | Provider request timeout |
| `LLAMA_CPP_STREAM_INCLUDE_USAGE` | `false` | Request token usage in native streaming responses. A pool entry can override this with `stream_include_usage`. |
| `ARCSPOT_MAX_CONCURRENCY` | `2` | Global admission slots |
| `ARCSPOT_MAX_QUEUE_SIZE` | `10` | Requests allowed to wait |
| `ARCSPOT_QUEUE_TIMEOUT_SECONDS` | `30` | Maximum queue wait |
| `ARCSPOT_RATE_LIMIT_CAPACITY` | `60` | Token bucket size per client |
| `ARCSPOT_RATE_LIMIT_REFILL_RATE` | `1` | Tokens added per second |
| `ARCSPOT_RATE_LIMIT_MAX_CLIENTS` | `10000` | Tracked clients |
| `ARCSPOT_WORKER_ID` | `llama_cpp-local` | Worker id in single-worker mode |
| `ARCSPOT_WORKER_MAX_CONCURRENCY` | Inherits the global concurrency limit | Single-worker request slots |
| `ARCSPOT_WORKER_TOKEN_CAPACITY` | Unset | Optional logical token budget in single-worker mode |
| `ARCSPOT_ADMIN_TOKEN` | Unset | Bearer token for administrative routes and worker diagnostics |
| `ARCSPOT_ADMIN_ALLOWED_ENDPOINTS` | Unset | JSON array of exact backend URLs permitted for dynamic registration |
| `ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS` | `10` | Health check period |
| `ARCSPOT_WORKER_HEALTH_TIMEOUT_SECONDS` | `3` | Health check timeout |
| `ARCSPOT_WORKER_HEALTH_FAILURE_THRESHOLD` | `3` | Failures before `UNHEALTHY` |
| `ARCSPOT_WORKER_HEALTH_DEGRADED_LATENCY_SECONDS` | `1.5` | Latency above which a worker is `DEGRADED` |
| `ARCSPOT_MOCK_TOKENS` | `24` | Tokens produced by the mock provider |
| `ARCSPOT_MOCK_TOKEN_DELAY_MS` | `35` | Delay per mock token |

</details>

### Worker pool (`ARCSPOT_WORKERS_JSON`)

A JSON list that replaces single-worker mode and lets several workers serve the same alias:

```json
[
  {
    "worker_id": "llama-a",
    "provider": "llama_cpp",
    "max_concurrency": 2,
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
| `token_capacity` | Optional per-worker budget. Each active request reserves its counted prompt tokens plus its output limit. |
| `provider` | `mock`, `llama_cpp` or `ollama` |
| `max_concurrency` | Integer ≥ 1, default 1 |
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

## 9. Quickstart

| Setup | Gateway port |
|---|---|
| Standalone examples | `8000` |
| Windows launcher, main gateway | `8001` |
| Two-worker experiments, experimental gateway | `8002` |

### Without a model (mock provider)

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

### With llama.cpp

Start a llama.cpp server that exposes an OpenAI-compatible `/v1` endpoint, for example:

```bash
llama-server -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --port 9931
```

Then point ARCSPOT at it:

```bash
cp .env.example .env      # Windows: Copy-Item .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Two workers behind one alias

> [!TIP]
> The `/workers/health` and `/workers/performance` endpoints require `ARCSPOT_ADMIN_TOKEN`
> (at least 32 ASCII characters without whitespace) configured before starting the gateway.
> Requests send the same token in the `Authorization: Bearer` header.

Set `ARCSPOT_WORKERS_JSON` to two entries that share `"id": "arcspot-chat"`, as in
[section 8](#8-configuration), and set `ARCSPOT_MAX_CONCURRENCY` to the sum of their slots. Then:

```bash
curl -s http://127.0.0.1:8000/v1/models/arcspot-chat/availability
curl -s -H "Authorization: Bearer ${ARCSPOT_ADMIN_TOKEN}" http://127.0.0.1:8000/workers/performance
```

### Measure it

```bash
python scripts/benchmark.py --url http://127.0.0.1:8000 --requests 20 --concurrency 1 --warmup 2 --max-tokens 32 \
  --model arcspot-chat --hardware "<your CPU/GPU>"
```

| Script | Purpose |
|---|---|
| [`benchmark.py`](scripts/benchmark.py) | Streaming benchmark with latency, TTFT and generation percentiles; writes a JSON report |
| [`analyze_diagnostics.py`](scripts/analyze_diagnostics.py) | Correlates a benchmark with the gateway's per-request timing log |
| [`analyze_performance.py`](scripts/analyze_performance.py) | Analyses a consolidated benchmark report |
| [`compare_benchmarks.py`](scripts/compare_benchmarks.py) | Compares benchmark runs |
| [`live_inference_probe.py`](scripts/live_inference_probe.py) | Generates steady real traffic to watch in Grafana |
| [`start_arcspot.ps1`](scripts/start_arcspot.ps1) / [`stop_arcspot.ps1`](scripts/stop_arcspot.ps1) | Start and stop the local Windows environment |

## 10. Validation and performance

ARCSPOT has been exercised end to end through a real `llama.cpp` server.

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

### Fault injection during an active request

The following were separate one-request runs, not part of the 100-request total.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "actorBkg": "#0f172a", "actorTextColor": "#f8fafc", "actorBorder": "#334155", "signalColor": "#475569", "noteBkgColor": "#fef9c3", "noteBorderColor": "#ca8a04", "noteTextColor": "#422006", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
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

> [!CAUTION]
> **Client contract.** Once delivery starts, HTTP 200 stays in effect. Check each SSE payload
> for an error. In the interrupted run the gateway sent partial text, an error and then `[DONE]`.
> Here `[DONE]` closed the stream after the error. The client must mark that answer incomplete.

<details>
<summary><strong>Check the streaming contract locally</strong></summary>

<br/>

From the repository root, with the Python environment active, run these regression tests.
They cover a clean stream with a finish reason, an interrupted stream with partial content,
and the ordering of content and worker failure in saved evidence.

```powershell
python -m pytest -q `
    tests/test_streaming_metadata_api.py::test_streaming_with_metadata_preserves_content_usage_and_finish_reason `
    tests/test_streaming_failure_contract.py `
    tests/test_finalize_stream_interruption.py
```

With the original experiment directory available, replay its audit offline. This checks the client
frames against the native task record and before/after counters. It takes the path to the saved run
and exits with code zero when the contract holds.

```powershell
$run = '.\results\stream_interruption\20261206-233053-232895'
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

In a separate sequential native prefill test, the 268-token input reused 267 tokens with the
cache enabled. Median prefill fell from 347–349 ms to about 13 ms across three repeats. A
fixed-output native decode run under Windows Performance Recorder measured 79.71 tokens/s at
concurrency one and 153.04 at four, with client P50 increasing from 1.603 s to 3.344 s.
These experiments use different request paths and output lengths.

📄 [Inference profiling](docs/inference_profiling.md) · [Prefill protocol](docs/prefill_experiments.md) · [Execution trace](docs/performance/ARCSPOT_execution_trace_review_20261206.md)

<details>
<summary><strong>Earlier single-worker streaming benchmark and live probe</strong></summary>

<br/>

`scripts/benchmark.py`: 20 requests, concurrency 1, 32 max tokens, no warmup.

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

Reading the numbers: time to first token is about 5% of total latency, so the end-to-end time is
dominated by generation. With only 20 samples, the upper percentiles are sensitive to individual
requests. This run did not establish the cause of the slowest request; use `--warmup` when
measuring steady-state performance.

**Earlier live probe** (27 requests): 0 failures, average latency 0.551 s (min 0.484 s, max 0.828 s),
56 prompt and 40 completion tokens per request, 1,080 tokens generated. The run protocols are in [`docs/validation/`](docs/validation).

</details>

**Behaviour under stress (mock provider).** Twenty simultaneous requests against four execution
slots and a queue of ten returned 14 successes and 6 immediate `503`s. A pool with one unreachable
worker routed every request to the healthy one. Both match the failure matrix in
[section 4](#4-request-lifecycle-and-failure-behaviour).

> [!NOTE]
> These are functional validations and single-host measurements. They are **not** a standardised
> benchmark or a production load test, and they do not isolate gateway overhead from engine time.

## 11. Testing

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The project targets Python 3.11, 3.12 and 3.13. Use a test run from the revision and interpreter
under review for test totals and coverage.

| Area | What is covered |
|---|---|
| Configuration and registries | Worker pool config validation, model registry, provider registry |
| Worker lifecycle and discovery | Manager, runtime, discovery leases, registrar, reconciler, cancellation during lifecycle transitions, startup failure |
| Reliability | Health monitor, circuit breaker, performance tracking, recovery, half-open concurrency |
| Providers | llama.cpp, Ollama, provider contract, provider timeouts |
| Routing and orchestration | Selection, capacity, failover, model routing, global admission with pools |
| Tooling | Benchmark, analysis and comparison scripts |
| Resource monitoring | Collectors, process registry, monitor, metric publisher |
| API and streaming | Endpoints, streaming metadata and cancellation, request cancellation, non-streaming metrics |
| Admission and rate limiting | Queue, timeout, rejection, token bucket, API behaviour |

Regression tests encode previously found failure scenarios (cancellation during registration,
repeated cancellation of a monitor, circuit breaker abandon) so the invariants stay protected.

## 12. Engineering decisions

| Decision | Why | Record |
|---|---|:---:|
| Explicit leases and permits for every reservation | Capacity must be recoverable after any cancellation | ADR 0001 |
| Generation tokens on state transitions and registrations | Late events must not overwrite newer state | ADR 0002 |
| Stop flag in addition to task cancellation | Shutdown must not depend on every callee propagating `CancelledError` | ADR 0003 |
| Latency enters routing only after a minimum history | Avoids steering traffic on statistically meaningless samples | |
| Health first, then load, then latency | A fast worker that is degraded must not beat a healthy one | |
| Reject instead of queueing when no worker has capacity | Queueing behind an unavailable pool only converts overload into timeouts | |
| Provider abstraction with a deterministic mock | The whole stack is testable, and demonstrable, without a model | |
| Strict configuration validation | Misconfiguration should fail at startup with a precise message | |

Architecture decision records live in [`docs/adr/`](docs/adr).

## 13. Project structure

```text
arcspot_ai_infrastructure/
├── app/
│   ├── main.py                      gateway, request pipeline, lifecycle
│   ├── admission.py                 concurrency limit and bounded queue
│   ├── rate_limit.py                token bucket
│   ├── model_registry.py            aliases, deployments, capabilities
│   ├── orchestration.py             worker selection and leases
│   ├── token_budget.py              per-worker token reservations
│   ├── worker_manager.py            registration, draining, shutdown
│   ├── worker_runtime.py            per-worker lifecycle
│   ├── worker_health.py             health monitor
│   ├── circuit_breaker.py           circuit breaker
│   ├── worker_performance.py        latency and failure statistics
│   ├── worker_discovery.py          leases and generations
│   ├── worker_discovery_monitor.py  reconciler
│   ├── dynamic_worker_registrar.py  registration with rollback
│   ├── worker_config.py             strict config validation
│   ├── schemas.py
│   ├── admin/                       authenticated worker registration and removal
│   ├── providers/                   base, registry, mock, llama_cpp, ollama
│   └── resource_monitoring/         collectors, models, monitor, process registry
├── tests/                           regression suite
├── scripts/                         benchmark, analysis, probes, start/stop
├── observability/                   prometheus.yml, alert rules, Grafana provisioning
├── docs/
│   ├── adr/                         architecture decision records
│   ├── assets/                      diagrams used in this README
│   ├── validation/                  fault experiment protocols
│   └── performance/                 native execution trace analysis
├── .github/workflows/ci.yml
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── pytest.ini
```

## 14. Known limitations

ARCSPOT is a single-process system. These are known gaps, not hidden ones:

| Area | Limitation |
|---|---|
| **Authentication** | No per-client inference authentication. The admin bearer token protects diagnostics and admin routes only; it does not provide per-client or tenant isolation. Keep the gateway on loopback for local testing or put it behind a trusted access layer. |
| **Rate limiting** | Keyed by the connection address. Behind a reverse proxy all clients share one address; per-API-key limits are planned. |
| **State** | In memory and single process. There is no shared state, so no horizontal scaling of the gateway itself. |
| **Streaming** | No replay or resume after a stream opens. A mid-stream provider error is reported as an SSE error event; the partial completion remains incomplete. |
| **Capacity** | Admission and worker capacity are configured separately and must be kept consistent by hand. |
| **Routing** | Failure rate is cumulative, not windowed, so an early burst of failures is remembered for a long time. |
| **Dynamic registration** | The [administrative HTTP API](app/admin/router.py) supports worker registration and removal. A standalone HTTP heartbeat endpoint remains on the roadmap. |
| **API surface** | Chat completions only. `max_tokens` is capped at 512, and parameters such as `top_p` or `tools` are accepted and ignored. |
| **Scale of validation** | One host with small models; no multi-node, GPU-aware or tenant-isolation testing. |

## 15. Roadmap

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "ui-sans-serif, system-ui, Segoe UI, Helvetica, Arial", "lineColor": "#64748b", "edgeLabelBackground": "#f1f5f9", "textColor": "#0f172a", "titleColor": "#64748b", "transitionLabelColor": "#0f172a", "signalTextColor": "#64748b", "sequenceNumberColor": "#ffffff"}}}%%
flowchart LR
    subgraph DONE["✅ Delivered"]
        direction TB
        d1["Gateway · OpenAI API · SSE"]
        d2["Admission + rate limiting"]
        d3["Health-aware routing + failover"]
        d4["Health monitor + circuit breaker"]
        d5["Discovery · registration · rollback"]
        d6["Metrics · Grafana · alerts"]
        d7["Two-worker validation"]
        d8["Admin worker endpoints"]
    end
    subgraph NEXT["🎯 Next"]
        direction TB
        n1["Reproducible reliability demo<br/>+ reference SSE client check"]
        n2["Service layer extracted<br/>from chat handler"]
        n3["Windowed failure rate"]
        n4["HTTP heartbeat endpoint"]
    end
    subgraph LATER["🔭 Later"]
        direction TB
        l1["API keys + per-key limits"]
        l2["Docker Compose stack"]
        l3["Multi-node coordination"]
        l4["GPU-aware scheduling"]
        l5["Tenant isolation · hardening"]
    end
    DONE --> NEXT --> LATER

    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef next fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef later fill:#f1f5f9,stroke:#64748b,color:#334155
    class d1,d2,d3,d4,d5,d6,d7,d8 done
    class n1,n2,n3,n4 next
    class l1,l2,l3,l4,l5 later
```

- [x] Gateway with OpenAI-compatible chat completions and streaming
- [x] Admission control and token-bucket rate limiting
- [x] Model registry with capability matching
- [x] Health-aware, latency-aware routing with failover
- [x] Per-worker health monitoring and circuit breaking
- [x] Lease-based discovery, dynamic registration, rollback and reconciliation
- [x] Prometheus metrics, Grafana dashboard, alert rules and per-request diagnostics
- [x] CI workflow for Python 3.11, 3.12 and 3.13
- [x] Validate distribution, health-based isolation and recovery with two local workers
- [x] Validate in-flight non-streaming retry and client-visible SSE interruption
- [x] Administrative HTTP endpoints for worker registration and removal
- [ ] Publish a reproducible single-host reliability demo and a reference SSE client check
- [ ] Service layer extracted from the chat completions handler
- [ ] HTTP heartbeat endpoint for worker lease renewal
- [ ] Windowed failure rate in routing
- [ ] API-key authentication and per-key rate limits
- [ ] Docker Compose stack (gateway, Prometheus, Grafana)
- [ ] Distributed coordination and multi-node orchestration
- [ ] GPU-aware scheduling and capacity management
- [ ] Tenant isolation and production hardening

> [!TIP]
> **Next milestone: a reproducible two-worker reliability demo.** The offline check in section 10
> can already replay the recorded interruption. The goal is to package a small shareable fixture and a
> reference client check for both terminal outcomes: a fresh checkout runs one documented command,
> recognises a complete answer and flags a partial answer ending in a provider error, using only saved
> events, with the result linked to the distribution, isolation and recovery results.

---

<div align="center">

**ARCSPOT** · engineering the infrastructure behind AI inference

<sub>Built with FastAPI · asyncio · llama.cpp · Prometheus · Grafana</sub>

</div>