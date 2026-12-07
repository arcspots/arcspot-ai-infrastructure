# ADR 0002 — Generation tokens for stale events

Status — Accepted, documenting the existing implementation.

## Context

An inference outcome may arrive after a circuit breaker has changed state. A
worker can also be removed and registered again under the same identifier while
an earlier operation is still running. Late results must be checked against the
current owner before they change state.

## Decision

Associate circuit breaker execution permits and discovery leases with a
generation. Validate the captured generation when applying an outcome or
performing lifecycle cleanup. Circuit outcomes from an older state generation
are ignored. Registration and removal validate the generation and, where needed,
the runtime identity before changing the active worker.

Native token-count results also retain their worker record identity. Routing
rejects counts produced for a worker record that has since been replaced.

## Implementation and verification

- [Circuit breaker](../../app/circuit_breaker.py)
- [Discovery leases](../../app/worker_discovery.py)
- [Dynamic registrar](../../app/dynamic_worker_registrar.py)
- [Token-aware routing](../../app/orchestration.py)
- [Circuit breaker tests](../../tests/test_circuit_breaker.py)
- [Discovery revocation tests](../../tests/test_worker_discovery_revocation.py)
- [Administrative stale-removal tests](../../tests/test_admin_stale_delete.py)

## Consequences

An identifier alone cannot establish ownership. Generations and object identity
must be propagated through operations that can outlive a state transition.
These guarantees apply to the gateway's in-memory lifecycle. Cross-process
coordination requires a separately designed shared ownership mechanism.
