# Changelog

All notable changes to ARCSPOT AI Infrastructure are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, a minor version can change behaviour.

## [Unreleased]

### Added

- Worker capacity shared between gateways through Redis (`ARCSPOT_SHARE_WORKER_CAPACITY=true`). Gateways that
  route to the same worker stay within its `max_concurrency` and `token_capacity` together, try another worker when
  one is full because of other gateways, and fall back to their own limits while Redis is unavailable.
- `scripts/validate_shared_capacity.py`, which runs two gateways, Redis and one slow worker with and without sharing.

## [0.4.0] - 2026-12-23

First tagged release. It covers the gateway as validated with two `llama.cpp` workers on one host,
plus deployment kits and benchmarks. It is not a managed production service: see
[known limitations](README.md#18-known-limitations).

### Added

- API keys, each with its own request rate and daily token limit, and a script that generates them.
- Shared client limits between several gateways through an optional Redis (`ARCSPOT_REDIS_URL`).
  Gateways keep serving with local limits when Redis fails, and send their usage once it is back.
- HTTP heartbeat endpoint so a worker can renew its registration lease.
- Docker Compose stack with the gateway, Prometheus and a provisioned Grafana dashboard, using the
  mock provider so no model is needed. A second Compose file runs two gateways with Redis.
- Kubernetes manifests (Kustomize): two gateways behind one Service with Redis, non-root pods on a
  read-only file system, and a CI job that deploys them to a kind cluster and checks a rolling restart.
- `arcspot-llama-bench`, a C++17 benchmark that links llama.cpp at a pinned release and measures
  prefill, generation, time to first token, inter-token latency and KV cache size.
- vLLM test kit that compares one GPU, two replicas and tensor parallelism on a two-GPU machine.
  It has not run on real GPUs yet, so it ships without results.
- Raw data behind every published benchmark number, with tests that recompute the README figures.
- Review of the GPU tuning experiments, including the ones that did not help.
- Interrupted stream example and tests for the offline SSE trace checker.
- MIT license.

### Changed

- Routing ranks workers by their recent failure rate, so a flaky worker gets less traffic.
- The chat completion pipeline moved out of `main.py` into its own module.
- README brought up to date with the features above.

### Fixed

- Streams that fail before the first chunk are retried on another worker, as non-streaming
  requests already were. Streams that fail after content still end with an SSE error.
- Grafana provisioning and the Windows scripts work from any clone location, including paths
  with spaces.
- Git can check out the long llama.cpp paths on Windows.

## [0.3.0] - 2026-11-14

Baseline: OpenAI-compatible gateway with admission control, token budgets, health-aware routing,
circuit breaking, dynamic worker registration, Prometheus metrics and fault-injection studies.

[0.4.0]: https://github.com/arcspots/arcspot-ai-infrastructure/compare/a10684d...v0.4.0
[0.3.0]: https://github.com/arcspots/arcspot-ai-infrastructure/tree/a10684d
