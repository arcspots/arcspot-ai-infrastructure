"""Interrupt one native task after the gateway has delivered SSE content.

Run on the dedicated two-worker Windows experiment. Uses public metrics and
the installed in-flight controller's guarded process inspection and restore.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4

if __package__:
    from .finalize_inflight_public import fresh_checks, healthy_idle, public_snapshot
    from .profile_inflight_failover import GatewayClient, WindowsControl, save, utc_now, valid_native, identity_same, counter
else:
    from finalize_inflight_public import fresh_checks, healthy_idle, public_snapshot
    from profile_inflight_failover import GatewayClient, WindowsControl, save, utc_now, valid_native, identity_same, counter


PORTS = (9931, 9932)
GATEWAY_PORT = 8002


def receive_stream(client, payload, first_content, finished, trace):
    """Consume one real client SSE response without client-side retries."""
    trace.update(client_post_calls=1, started_at_utc=utc_now(), events=[])
    started = time.monotonic()
    request = urllib.request.Request(
        client.gateway + '/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=60) as response:
            trace['http_status'] = response.status
            trace['response_request_id'] = response.headers.get('X-Request-ID')
            trace['diagnostic_id'] = response.headers.get('X-Diagnostic-ID')
            for raw in response:
                line = raw.decode('utf-8').strip()
                if not line.startswith('data: '):
                    continue
                frame = line[6:]
                trace['events'].append(dict(received_at_utc=utc_now(), data=frame))
                if frame == '[DONE]':
                    continue
                event = json.loads(frame)
                if any(choice.get('delta', {}).get('content') for choice in event.get('choices', [])):
                    first_content.set()
    except Exception as exc:
        trace['client_error'] = f'{type(exc).__name__}: {exc}'
    finally:
        trace['elapsed_seconds'] = time.monotonic() - started
        trace['finished_at_utc'] = utc_now()
        finished.set()


def assess_wire(trace, request_id):
    frames = [e['data'] for e in trace.get('events', [])]
    parsed = [json.loads(frame) for frame in frames if frame != '[DONE]']
    chunks = [e for e in parsed if any(c.get('delta', {}).get('content') for c in e.get('choices', []))]
    errors = [e for e in parsed if e.get('error', {}).get('type') == 'inference_provider_error']
    finish = [e for e in parsed if any(c.get('finish_reason') for c in e.get('choices', []))]
    return bool(trace.get('http_status') == 200 and trace.get('client_post_calls') == 1
        and not trace.get('client_error')
        and trace.get('response_request_id') == request_id and trace.get('diagnostic_id')
        and chunks and all(e.get('id') == 'chatcmpl-' + request_id for e in chunks)
        and len(errors) == 1 and not finish and frames[-1:] == ['[DONE]']
        and parsed.index(errors[0]) > parsed.index(chunks[0]))


def new_active_task(baseline_slot, active_slot):
    if baseline_slot is None:
        return False
    task_id = active_slot.get('id_task')
    previous_task_id = baseline_slot.get('id_task')
    return (type(task_id) is int and
            (previous_task_id is None or task_id != previous_task_id))


def run(project, output, *, control=None, client=None, monitor_timeout=10, restore_timeout=90):
    output.mkdir(parents=True, exist_ok=False)
    control = control or WindowsControl(output / 'control-io')
    client = client or GatewayClient('http://127.0.0.1:8002', '')
    trace = {}
    result = dict(passed=False, started_at_utc=utc_now(),
                  scope='One SSE request; interrupt its native backend after the first content frame.')
    first_content, finished = threading.Event(), threading.Event()
    job = None
    victim = None
    before = None
    try:
        before = control.inspect(PORTS, GATEWAY_PORT)
        save(output / 'host-before.json', before)
        blockers = []
        controllers = before.get('other_controllers') or []
        if controllers:
            pids = ', '.join(str(process['ProcessId']) for process in controllers)
            blockers.append(f'Another in-flight controller is active (PID {pids}).')
        ram = before.get('available_ram_mib')
        if ram is None:
            blockers.append('Available RAM could not be measured.')
        elif ram < 1024:
            blockers.append(f'Available RAM: {ram} MiB. This experiment requires 1024 MiB.')
        if blockers:
            raise RuntimeError(' '.join(blockers))
        if not before['gateway'] or any(not valid_native(before['backends'].get(str(p)), p) for p in PORTS):
            raise RuntimeError('Expected gateway and two native backends are required.')
        slots = {str(p): client.slots(p) for p in PORTS}
        if any(s['is_processing'] for entries in slots.values() for s in entries):
            raise RuntimeError('Native backends must be idle and dedicated to this experiment.')
        initial_metrics = client.metrics()
        initial = public_snapshot(initial_metrics, PORTS)
        if not healthy_idle(initial):
            raise RuntimeError('Both workers must be healthy with full available capacity.')
        save(output / 'native-slots-before.json', slots)
        (output / 'metrics-before.prom').write_text(initial_metrics, encoding='utf-8')
        request_id = 'stream-fault-' + uuid4().hex
        payload = dict(model='arcspot-chat', stream=True, max_tokens=128, temperature=0,
            request_id=request_id, messages=[dict(role='user', content=(
                f'Experiment {request_id}. Write integers 1 to 2000, separated by commas. '
                'Continue until the output budget is reached. No explanation.'))])
        save(output / 'request.json', payload)
        job = threading.Thread(target=receive_stream,
            args=(client, payload, first_content, finished, trace), daemon=True)
        job.start()
        deadline = time.monotonic() + monitor_timeout
        while time.monotonic() < deadline and not finished.is_set():
            if not first_content.wait(.01):
                continue
            active = [(p, s) for p in PORTS for s in client.slots(p) if s['is_processing']]
            if len(active) != 1:
                raise RuntimeError('Expected exactly one processing native task after first content.')
            port, slot = active[0]
            original = next((s for s in slots[str(port)] if s['id'] == slot['id']), None)
            if not new_active_task(original, slot):
                save(output / 'unverified-native-task.json', dict(
                    port=port, baseline_slot=original, active_slot=slot))
                raise RuntimeError(
                    'Native /slots did not identify a new active task; fault injection was refused.'
                )
            if finished.is_set():
                raise RuntimeError('The stream completed before the fault could be injected.')
            current = public_snapshot(client.metrics(), PORTS)
            assignments = {w['worker_id']:w['active_requests'] for w in current['workers']}
            if assignments.get(f'llama-{port}') != 1 or sum(assignments.values()) != 1:
                raise RuntimeError('Native task does not correspond to one gateway request.')
            victim = port
            save(output / 'fault-candidate.json', dict(port=port, slot=slot))
            fault = control.stop_task(port, before['backends'][str(port)], slot)
            result['fault'] = fault
            save(output / 'fault.json', fault)
            print(f'Native task interruption requested on {port}: {bool(fault.get("stopped"))}', flush=True)
            break
        if victim is None:
            raise RuntimeError('No eligible active native task after client content was observed.')
        if not finished.wait(65):
            raise RuntimeError('Client stream did not finish within 65 seconds.')
        save(output / 'client-stream.json', trace)
        after_metrics = client.metrics()
        (output / 'metrics-after-request.prom').write_text(after_metrics, encoding='utf-8')
        def delta(name, labels):
            return counter(after_metrics, name, labels) - counter(initial_metrics, name, labels)

        outcomes = {name: delta('arcspot_inference_outcomes_total', {'outcome': name})
                    for name in ('success','failure','cancelled')}
        stream_error = delta('arcspot_http_requests_total',
            {'streaming':'true','status':'stream_error'})
        attempts = {str(p): {name: delta('arcspot_worker_inference_attempts_total',
            {'worker_id':f'llama-{p}','outcome':name})
            for name in ('success','failure','cancelled')} for p in PORTS}
        survivor = next(p for p in PORTS if p != victim)
        final_snapshot = public_snapshot(after_metrics, PORTS)
        result.update(http_status=trace.get('http_status'),
            client_observed_contract=assess_wire(trace,request_id),
            request_outcome_deltas=outcomes,worker_attempt_deltas=attempts,
            stream_error_delta=stream_error,
            request_contract_passed=bool(result['fault'].get('stopped')
                and result['fault'].get('processing_rechecked') is True
                and result['client_observed_contract']
                and outcomes == {'success':0.,'failure':1.,'cancelled':0.}
                and attempts[str(victim)] == {'success':0.,'failure':1.,'cancelled':0.}
                and attempts[str(survivor)] == {'success':0.,'failure':0.,'cancelled':0.}
                and stream_error == 1 and healthy_idle(final_snapshot)))
        save(output / 'request-result.json', result)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if job and job.is_alive():
            finished.wait(65)
        if trace:
            save(output / 'client-stream.json', trace)
        try:
            if victim is not None:
                recovery_baseline = public_snapshot(client.metrics(), PORTS)
                action = control.restore(victim, before, project, output)
                save(output / 'restore-action.json', action)
            deadline = time.monotonic() + (restore_timeout if victim is not None else 0)
            while time.monotonic() < deadline:
                snapshot = public_snapshot(client.metrics(), PORTS)
                availability = client.get('/v1/models/arcspot-chat/availability')
                health_deltas, fresh = fresh_checks(recovery_baseline, snapshot)
                if (healthy_idle(snapshot) and availability.get('available_capacity') == 4
                    and availability.get('deployments', {}).get('healthy') == 2
                    and fresh and all(client.native_ready(p) for p in PORTS)
                    and all(not slot['is_processing'] for p in PORTS for slot in client.slots(p))):
                    after = control.inspect(PORTS, GATEWAY_PORT)
                    result['environment_restored'] = bool(
                        identity_same(before['gateway'], after['gateway'])
                        and all(valid_native(after['backends'].get(str(p)), p) for p in PORTS)
                        and all(identity_same(before['backends'][str(p)], after['backends'][str(p)])
                                for p in PORTS if p != victim)
                        and (not result.get('fault', {}).get('stopped') or not identity_same(
                             before['backends'][str(victim)], after['backends'][str(victim)])))
                    save(output / 'host-after.json', after)
                    result['recovery_health_check_deltas'] = health_deltas
                    break
                time.sleep(.25)
            if victim is None:
                result['restoration_not_needed'] = 'No native backend was selected for interruption.'
            elif not result.get('environment_restored'):
                result['restore_error'] = 'Healthy idle capacity four and original gateway/survivor identities were not verified.'
        except Exception as exc:
            result['restore_error'] = f'{type(exc).__name__}: {exc}'
        result['passed'] = bool(result.get('request_contract_passed') and result.get('environment_restored'))
        result['finished_at_utc'] = utc_now()
        save(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Real native process interruption requires Windows.')
    project = args.project.resolve()
    if not (project/'scripts/profile_inflight_failover.py').is_file() or not (
        project/'scripts/finalize_inflight_public.py').is_file():
        parser.error('Install the corrected in-flight controller and public finalizer first.')
    output = project/'results/stream_interruption'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    print(f'Results: {output}', flush=True)
    result = run(project, output)
    print(f"HTTP status: {result.get('http_status', 'not observed')}")
    print(f"Partial-content/error contract: {result.get('request_contract_passed', 'not evaluated')}")
    if result.get('restoration_not_needed'):
        print('Restoration: not needed (no backend interruption).')
    else:
        print(f"Environment restored: {result.get('environment_restored', False)}")
    print(f"Streaming interruption passed: {result['passed']}")
    for key in ('error','restore_error'):
        if result.get(key):
            print(f'{key}: {result[key]}')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
