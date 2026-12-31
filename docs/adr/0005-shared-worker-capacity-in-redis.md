# ADR 0005 — Shared worker capacity in Redis

Status — Accepted. Second step towards several coordinated gateways, after
[ADR 0004](0004-shared-client-limits-in-redis.md).

## Context

Each gateway counted the requests and reserved tokens of a worker on its own.
Two gateways that route to the same llama.cpp server could therefore send it
twice its `max_concurrency` and twice its `token_capacity`. The only defence was
to divide both numbers between the gateways by hand, which wastes capacity when
traffic is uneven and has to be redone whenever a gateway is added.

## Decision

With `ARCSPOT_SHARE_WORKER_CAPACITY=true` and `ARCSPOT_REDIS_URL`, every gateway
takes a lease in Redis before it sends a request to a worker.

- The leases of a worker are one sorted set, scored by expiry. One Lua script
  removes expired leases, counts the rest and adds the new one only if both the
  slot limit and the token limit still hold, so two gateways cannot take the
  last slot together.
- The local count stays in place. A worker must have room locally first, and
  the shared count only decides whether it also has room across all gateways.
  Routing still orders workers by health, local load and latency; when the
  first choice is full elsewhere, the next one is tried, including workers of a
  lower health level.
- A lease lives for 60 seconds and the owning gateway renews its leases every
  20 seconds, so a long stream keeps its slot and a crashed gateway gives its
  slots back within a minute. Renewal never re-creates a lease that is gone,
  so a release cannot be undone by a renewal that arrives late.
- Releasing only queues the removal, like the token settlements of ADR 0004, so
  request cancellation cannot skip it. A reservation whose answer is lost, or
  whose request is cancelled while it waits for Redis, queues a removal too.
- If Redis fails or is slow, routing uses the local limits alone and keeps
  serving, exactly as client limits do.
- Sharing is opt-in. A deployment that already divides capacity between
  gateways would otherwise be limited twice.

## Alternatives

- **Hold the shared count in Redis only.** Fewer moving parts, but a Redis
  outage would leave the gateway with no limit at all for its workers.
- **A Redis call per request without leases.** Counters that are incremented
  and decremented drift forever after a gateway crash. Leases with an expiry
  recover on their own.
- **Call Redis outside the routing lock.** Other requests would not wait for
  Redis, but two local requests could then pick the same last slot. The
  call happens under the routing lock; its timeout (0.25 s by default) bounds
  the delay, and after a failure no request waits for Redis.

## Implementation and verification

- [Coordination](../../app/coordination.py): `SharedWorkerCapacity` and its scripts
- [Orchestration](../../app/orchestration.py): ordering and shared reservation
- [Tests](../../tests/test_shared_worker_capacity.py): limits across gateways,
  concurrency, expiry, renewal, cancellation, lost answers and outages
- [Validation](../validation/shared_worker_capacity.md): two real gateway
  processes, a real Redis and one slow worker

## Consequences

- All gateways must use the same `worker_id` for the same server, and the same
  `max_concurrency` and `token_capacity` for it. The limits of the request that
  reserves are the ones checked.
- Every routing decision for a shared worker costs one Redis round trip.
- During an outage each gateway can use the whole capacity of a worker.
  Requests admitted during the outage are not in Redis after it, so for as long
  as they run, other gateways can overbook by that much.
- A gateway that keeps running but cannot reach Redis for over a minute loses
  its leases; the same overbooking applies until its requests end.
- Load figures in routing and in `/workers/health` remain local. A gateway
  prefers the worker that is idle for itself, not the one that is idle overall.
