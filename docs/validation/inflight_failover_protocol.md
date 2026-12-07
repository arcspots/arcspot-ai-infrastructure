# Non-streaming in-flight failover experiment

This controller sends one client request, observes a new native task, interrupts its backend process and checks whether ARCSPOT retries through the surviving worker. It then restores the interrupted backend without restarting the gateway.

## Preconditions

- Use the PowerShell session that launched the multi-worker gateway; `ARCSPOT_ADMIN_TOKEN` must still be present there. The controller reads it from the process environment and does not print or save it.
- Gateway: `127.0.0.1:8002`; workers `llama-9931` and `llama-9932`; two concurrent requests and logical token capacity 2048 per worker; global concurrency four.
- Both backends must be healthy and idle, with `/slots` available. There must be no other inference clients using either backend during the experiment, including another gateway sharing port 9931.
- Expected native launch parameters: Qwen2.5-0.5B-Instruct GGUF Q4_K_M, Vulkan0, 99 GPU layers requested, two CPU threads, context 2048, predict 128, loopback binding and metrics enabled.
- The baseline used for this experiment has circuit failure threshold two and no prior consecutive inference failures. The controller refuses a repeat with existing consecutive failures; run a successful two-worker load before repeating to avoid combining multiple fault episodes.
- Both models are already loaded. The controller requires at least 1 GiB available RAM before sending its request; it does not add a third model process.

## Execution

Extract the package in the ARCSPOT project root. In the existing PowerShell session:

```powershell
Set-Location 'Z:\arcspot_ai_infrastructure'
python -m pytest -q .\tests\test_profile_inflight_failover.py
if ($LASTEXITCODE -ne 0) { throw 'Controller tests failed.' }
python .\scripts\profile_inflight_failover.py --project .
```

The Python controller invokes fixed PowerShell commands for Windows process inspection, task rechecking and termination. Helper input and output use files, with a bounded wait for the helper process; the controller does not wait for EOF on descendant-held pipes. Native restoration uses a detached Python `Popen` call with file-backed logs and no wait for the service to exit. The launch PID is not assumed to be the final listener PID. The administrative credential is removed from the native launch environment.

This does not change execution policy. Arguments and paths are transferred as JSON rather than interpolated into shell commands. The administrative credential is not a command-line argument or an output field. Another detected in-flight controller prevents a new experiment or finalization.

The selected victim may be either port 9931 or port 9932. Selection follows the gateway's actual routing decision. If another application shares that backend, it observes the same temporary interruption; dedicate the backends to this test.

## Sequence and evidence

1. Capture process identities, native slots, health, performance counters and metrics. Require idle native slots, full unreserved token budgets and no active or queued gateway requests. Check that each listener is the expected llama.cpp process with the expected arguments.
2. Send exactly one non-streaming POST with a unique `request_id`, temperature zero and maximum output 128. The synthetic prompt requests a long integer sequence to provide an observation window. Early completion is still possible.
3. Poll `/slots` for a new `id_task` with `is_processing=true`. Require one active native task and one assigned gateway request on the same worker.
4. The Windows helper rechecks listener PID, creation time, command line, slot ID and task ID immediately before stopping it. If the same single native task is no longer active, termination is refused. The controller does not retry its client POST.
5. Capture the client response, the gateway diagnostic event, worker attempt deltas, final request-outcome deltas and released reservations.
6. In `finally`, restore the selected backend using its original validated model and launch settings. If the expected backend is already listening, reuse it; an unexpected listener is not terminated. Wait up to 90 seconds for healthy idle capacity four and a successful victim health check started after the restoration request. A cached healthy snapshot from before the failure is insufficient. Verify unchanged gateway and survivor PID/creation-time pairs and a replacement identity for a backend that was actually stopped.

Native processing is correlated with the single controlled gateway request under the exclusive-use precondition. The native API does not expose ARCSPOT's diagnostic ID. Request completion racing with termination is handled by the acceptance checks rather than assumed away.

## Acceptance criteria

- The task was rechecked as active and its backend was stopped.
- One client POST produced HTTP 200, matching request/response identity, non-empty content and reported completion tokens in the range 1–128.
- Worker deltas contain exactly two attempts: one failed attempt on the interrupted worker and one successful attempt on the other worker. Any extra attempts invalidate the proof.
- The gateway's final request-outcome delta is one success, zero failures and zero cancellations. A failed worker attempt can therefore coexist with one successful client request.
- The client `X-Diagnostic-ID` maps to exactly one gateway completion event with `streaming=false`, `outcome=success` and the surviving worker.
- Active requests, queued requests and reserved tokens return to zero; both workers expose 2048 available tokens after the request settles.
- The gateway and surviving process keep their identities; the interrupted backend is replaced and the pool returns to two healthy workers and capacity four.

Overall success requires functional failover, diagnostic proof and environment restoration. A request that finishes before a fault is exercised is not a passing failover result. A successful retry with failed restoration is also not an overall pass.

This experiment does not assert circuit opening: one inference failure is below the configured threshold of two. It exercises a JSON response that the gateway can retry before returning the completed body. Streaming response recovery requires a separate protocol.

## Outputs

Files are written under `results/inflight_failover/<timestamp>/`:

| File | Evidence |
|---|---|
| `request.json`, `client-response.json` | Single client payload, HTTP result, identity and elapsed time |
| `host-before.json`, `host-after.json` | Process PID/creation-time pairs, native command lines and available memory |
| `native-slots-before.json`, `slot-observations.json`, `fault-candidate.json`, `fault.json` | Idle state, observed new task and fresh-check/termination result |
| `performance-before.json`, `performance-after-request.json`, `attempt-deltas.json`, `attempt-deltas.csv` | Exact inference attempt accounting |
| `metrics-before.prom`, `metrics-after-request.prom` | Request outcomes, reservations and other gateway counters |
| `gateway-diagnostic.json` | Correlated final gateway event |
| `health-before.json`, `health-after-request.json`, `health-restored.json`, `availability-restored.json` | Before, settled-request and recovered pool state |
| `restore-action.json`, `restored-<port>.out.log`, `restored-<port>.err.log` | Backend restoration action and native startup logs |
| `result.json` | Functional, diagnostic, identity, cleanup and restoration checks |
| `request-result.json` | Request validation checkpoint saved before native restoration |
| `control-io/` | Fixed PowerShell helper input, stdout and stderr, without the administrative credential |

Files are recorded as each stage completes; early refusal or failure can leave only the completed stages. Restoration failures are recorded explicitly. Forced termination of the controller or closing its terminal can prevent completion of the finalization flow; inspect the saved result and live services in that case.

## Finalize a saved request after controller interruption

The Windows run `20261206-210603-670790` completed its single client request with HTTP 200 in 6.5868 seconds. Saved worker deltas showed one failed attempt on `llama-9931` and one successful attempt on `llama-9932`; the response diagnostic ID matched the final successful non-streaming event. Live inspection subsequently showed both workers healthy, capacity four, gateway PID 9496, survivor PID 2312 and replacement PID 11756.

The original controller did not return from its restoration helper, leaving no `restore-action.json` or `result.json`, although the replacement backend was already serving. The precise Windows launcher/handle mechanism has not been established. The repaired controller removes the PowerShell relaunch step and pipe-backed helper transport. Local regression tests substitute Windows process creation; the repaired bridge still needs execution on the Windows host.

Stop only the Python processes running the stuck controller, after checking their command lines. Do not stop gateway/backend processes or terminate a process tree. Use the PowerShell session retaining the gateway administrative credential, install the guarded update, then run:

```powershell
python .\scripts\profile_inflight_failover.py --project . --finalize-run '.\results\inflight_failover\20261206-210603-670790'
```

Finalization reads the original request, response, fault/task observation, performance snapshots, metrics and diagnostic event. It recomputes the checks rather than trusting a previous summary. It sends no inference POST and stops no process. An expected backend already listening is reused; if absent, it can be restored with the validated native parameters. An unexpected listener is refused.

Fresh health, capacity and process identities are then checked against the original `host-before.json`. Original request evidence is preserved. New evidence uses the `finalization-` prefix. An existing `result.json` is backed up under a unique name before writing the final result. Invalid saved proof cannot become a passing result merely because the pool is healthy now.

## Local verification

Seventeen controller regressions cover the real ARCSPOT gateway over local HTTP with native endpoint fixtures, substituted process control and Windows launch mocks:

- Active native connection interruption causes one worker failure, one successful retry and one client response.
- A finished or unobserved task is not accepted as a failover success.
- Restoration failure preserves request evidence and fails the overall experiment.
- A refused fresh-task check does not claim a successful fault injection.
- Unexpected attempt counts invalidate the exact single-request proof.
- A busy native preflight sends no client request and stops no process.
- Prior consecutive inference failures require a successful load before repeat.
- A stale healthy snapshot cannot prove recovery of the interrupted backend.
- Windows helpers use files and bounded process waits, including a helper that fails to exit after termination.
- Native restoration launches directly, does not wait for service exit and excludes the administrative credential.
- Restoration reuses expected listeners and refuses unexpected listeners.
- Saved-run finalization sends no inference request, stops no backend and preserves original evidence.
- A still-running controller blocks finalization.
- Extra attempts, mismatched task identity or a mismatched diagnostic ID invalidate the corresponding proof.

The original controller suite passed eight tests on the Windows host. The repaired controller's seventeen regressions pass on Linux/Python 3.12. The complete suite passed **1350 tests** in **29.26 seconds**, with one installed Starlette/httpx deprecation warning. Host proxy variables were removed only from the full-suite test process after an unrelated missing SOCKS dependency prevented one benchmark test from constructing its HTTP client. The delivery includes the passing full-suite log and dependency versions. Python 3.11 grammar checks also pass for both Python files.

The Windows process bridge and real GPU interruption are not exercised by those Linux fixture tests. The repaired Windows bridge and saved-run finalization remain host validation steps. This correction changes only the controller, its tests and this protocol; it changes no application module or service configuration.
