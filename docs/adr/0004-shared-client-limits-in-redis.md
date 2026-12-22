# ADR 0004 — Shared client limits in Redis

Status — Accepted. First step towards several coordinated gateways.

## Context

Every limit lived in the memory of one gateway. With two gateways behind a load
balancer, a client could use its request rate and daily tokens twice, and a
restart forgot the daily usage. Admission slots, worker capacity, circuit
breakers and dynamic registrations are also local, but they protect capacity
that an operator can divide between gateways. A client limit cannot be divided,
because the client does not choose which gateway answers.

## Decision

Share client limits first, through an optional Redis.

- Without `ARCSPOT_REDIS_URL` no Redis code runs on the request path.
- Each decision is one Lua script, so concurrent gateways cannot both take the
  last token. Request buckets use the clock of the Redis server.
- A daily token reservation is an entry with an expiry, so a crashed gateway
  returns what it held after 15 minutes.
- Ending a reservation only adds it to a queue. A background task sends it, so
  request cancellation cannot interrupt it. Each settlement has an id that Redis
  remembers for an hour, so repeating it after a lost answer charges once.
- If Redis fails or is slow, gateways apply their own limits and keep serving.
  Requests stop calling Redis until a background check succeeds; the usage
  recorded in the meantime is then sent.

## Alternatives

- **Reject requests while Redis is down.** Limits would stay exact, but the
  optional component would become a single point of failure for inference.
- **Share worker capacity in the same step.** Worker selection combines slots,
  token budgets, health and circuit state under one local lock. Moving that to
  Redis needs its own design and fault tests.

## Implementation and verification

- [Coordination](../../app/coordination.py)
- [Coordination tests](../../tests/test_coordination.py)

## Consequences

- During an outage a client can use up to its limit on each gateway.
- All gateways need the same limits for a key, and synchronised clocks, because
  the UTC day of the token limit comes from the gateway.
- Usage is lost if Redis loses its data; gateways that keep running still apply
  the usage they served themselves.
- Worker capacity must still be divided between gateways by hand.
