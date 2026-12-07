# ADR 0001 — Explicit leases with shielded release

Status — Accepted, documenting the existing implementation.

## Context

Admission slots, worker slots and logical token budgets are shared capacity.
Client disconnects, timeouts and service shutdown can cancel a coroutine while it
is returning capacity. A failed cleanup can prevent later requests from entering.

## Decision

Represent capacity reservations with explicit lease objects. Start release once
in a retained asyncio task and await it through `asyncio.shield`. Repeated release
calls await the same operation. Worker leases carry their reserved token count
so release returns both the request slot and its token reservation.

Shielding allows cleanup to continue when the caller is cancelled. The caller can
still receive `CancelledError`, so lifecycle owners must account for pending
cleanup during shutdown. Process termination can end pending tasks.

## Implementation and verification

- [Admission leases](../../app/admission.py)
- [Worker leases](../../app/orchestration.py)
- [Admission tests](../../tests/test_admission.py)
- [Worker cleanup and cancellation tests](../../tests/test_worker_cleanup_cancellation.py)
- [Token budget tests](../../tests/test_token_budget.py)

## Consequences

Ownership and release are visible in the request lifecycle. Reviewers must check
every exit path, including provider failure, cancellation and retry, for eventual
release. Logical budgets describe reservations in the gateway and require
consistent configuration with the native server.
