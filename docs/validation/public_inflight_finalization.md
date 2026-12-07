# Public finalization of saved in-flight failover evidence

Use this finalizer when the original administrative PowerShell environment is unavailable but the original gateway and both recovered native backends are still running. It requires the installed in-flight controller correction. It does not recover or replace an administrative credential, change authentication, restart the gateway, stop a backend, launch a service or send inference requests.

## Run

Apply the accompanying package with its guarded installer, then from the project root:

```powershell
python .\scripts\finalize_inflight_public.py --project . --run '.\results\inflight_failover\20261206-210603-670790'
```

The finalizer imports the installed controller's saved-request auditor and bounded Windows process-inspection helper. The request auditor recomputes the original fault/task identity, one failed worker attempt, one successful retry, single matching client response, diagnostic event, request-outcome deltas and released reservations from the saved evidence. Current healthy services alone cannot establish that the original failover passed.

## Public recovery proof

All network requests in this finalizer are GETs to existing public endpoints:

- Gateway `/health`, `/metrics` and `/v1/models/arcspot-chat/availability`.
- Native `/health` and `/slots` on the two expected backend ports.

There are no requests to protected `/workers/*` endpoints. Windows inspection checks the existing listeners without terminating any process.

The health monitor runs checks sequentially per worker. The finalizer records a new metrics baseline, then requires at least two additional successful monitor checks on each worker, with no additional failed checks. One check could have been in progress at the baseline scrape; two completions establish that at least one successful check started afterward. Counter resets, missing required gauges, duplicate series and non-finite values cannot pass.

Both workers must expose healthy status, zero consecutive health failures, zero active requests, maximum concurrency two, available capacity two, token capacity 2048, zero reserved tokens and 2048 available tokens. Global active and waiting requests must be zero. The public availability response must show exactly two healthy deployments, both expected routable workers and capacity four. Both native health endpoints must respond ready, and native slots must be idle.

PID and creation-time pairs are compared with the original `host-before.json`: gateway and survivor must be unchanged, while the interrupted backend must have a replacement identity. Both native command lines must match the experiment's expected model and launch settings. An absent or unexpected listener is refused; this finalizer does not restore it.

This proves fresh public monitor activity using counters. It does not reconstruct the protected `last_checked_at` field; the method is recorded explicitly in the result.

## Output and validation

Original request/fault/metrics evidence is preserved. New evidence has the `finalization-public-` prefix, including metrics before/after, parsed worker state, health-check counter deltas, native slots, process identities and public availability. `result.json` records the final checks and `finalization_method=public-get-endpoints`. An existing result is preserved under a unique `result-before-public-finalization-*.json` name.

Ten additional regressions exercise public-only finalization with an empty credential against the real local gateway and native HTTP fixtures. They cover preservation/no mutations, frozen metrics, missing gauges, changed survivor identity, invalid saved attempt evidence, duplicate/non-finite metrics and the requirement for two new successful checks. The combined controller/finalizer suite has 27 passing tests. The complete suite passed 1360 tests in 35.36 seconds on Linux/Python 3.12, with one installed Starlette/httpx deprecation warning. Python 3.11 grammar checks also passed. Windows process creation remains mocked in these local tests; real Windows finalization remains a host verification step. See the package's validation logs for complete suite results.
