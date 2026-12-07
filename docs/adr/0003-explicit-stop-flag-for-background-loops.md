# ADR 0003 — Explicit stop flag for background loops

Status — Accepted, documenting the existing implementation.

## Context

Worker health checks and discovery reconciliation run in background tasks.
Cancellation must cooperate with the provider being awaited. A provider that
suppresses cancellation can otherwise allow its owner loop to begin another
iteration during shutdown.

## Decision

Use an explicit stop request alongside task cancellation. Set the stop request
before cancelling the background task, check it around loop iterations, and
retain the task reference while awaiting termination. A completed provider call
then returns control to a loop that can observe the shutdown request.

The flag makes shutdown intent persistent. A provider call that never returns
still requires an effective deadline or process-level recovery.

## Implementation and verification

- [Worker health monitor](../../app/worker_health.py)
- [Discovery reconciler](../../app/worker_discovery_monitor.py)
- [Health monitor tests](../../tests/test_worker_health.py)
- [Discovery monitor tests](../../tests/test_worker_discovery_monitor.py)

## Consequences

Lifecycle owners must set stop state in the correct order and reset it when
starting a new task. Shutdown tests must exercise cancellation suppression,
repeated cancellation and task completion under the supported interpreters.
