# Shared worker capacity: two gateways, one worker

Checks [ADR 0005](../adr/0005-shared-worker-capacity-in-redis.md) with real processes: a Redis server, two
gateway processes (uvicorn) and one fake llama.cpp server that both gateways route to. The fake holds each
request for one second and records how many it serves at the same time. Each mode sends the same burst of
concurrent requests, half to each gateway.

```bash
python scripts/validate_shared_capacity.py --slots 3 --requests 12 --output docs/validation/shared_worker_capacity.json
```

Run on 2026-12-31 on a 4-vCPU Linux cloud VM, Python 3.13, Redis 7.0.15. Raw result:
[`shared_worker_capacity.json`](shared_worker_capacity.json).

| Worker capacity | Accepted | Rejected (503) | Peak requests at the worker | Worker limit |
|---|---:|---:|---:|---:|
| Per gateway | 6 | 6 | **6** | 3 |
| Shared through Redis | 3 | 9 | **3** | 3 |

Per gateway, each gateway allowed the worker's three slots for itself, so the worker received twice its limit.
Shared through Redis, the two gateways together stayed at the limit. Rejections are immediate `503`s, the
gateway's normal answer when no worker has room.

The script exits with code 1 if the shared mode exceeds the limit. Crash recovery, lease renewal, cancellation,
lost answers and Redis outages are covered by [`test_shared_worker_capacity.py`](../../tests/test_shared_worker_capacity.py).
