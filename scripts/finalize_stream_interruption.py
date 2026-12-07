"""Audit a saved SSE interruption and verify recovered public worker health.

Uses saved request files and public GET endpoints. Never sends inference or
stops/starts a native service. Standard library only.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
from uuid import uuid4

if __package__:
    from . import profile_stream_interruption as stream
    from . import profile_inflight_failover as base
    from .finalize_inflight_public import public_snapshot, healthy_idle, fresh_checks
else:
    import profile_stream_interruption as stream
    import profile_inflight_failover as base
    from finalize_inflight_public import public_snapshot, healthy_idle, fresh_checks


def read(output, filename):
    return json.loads((output / filename).read_text(encoding='utf-8-sig'))


def audit_saved_request(output):
    payload = read(output, 'request.json')
    trace = read(output, 'client-stream.json')
    candidate = read(output, 'fault-candidate.json')
    fault = read(output, 'fault.json')
    baseline_slots = read(output, 'native-slots-before.json')
    before = (output / 'metrics-before.prom').read_text(encoding='utf-8-sig')
    after = (output / 'metrics-after-request.prom').read_text(encoding='utf-8-sig')
    victim = candidate['port']
    if victim not in stream.PORTS:
        raise ValueError('Fault candidate used an unexpected native port.')
    survivor = next(p for p in stream.PORTS if p != victim)
    observed = candidate['slot']
    original = next((s for s in baseline_slots[str(victim)] if s['id'] == observed['id']), None)
    frames = [event['data'] for event in trace.get('events', [])]
    content_events = [e for e in trace.get('events', []) if e['data'] != '[DONE]' and
        any(c.get('delta', {}).get('content') for c in json.loads(e['data']).get('choices', []))]
    if content_events and fault.get('stop_requested_at_utc'):
        first_content_at = datetime.fromisoformat(content_events[0]['received_at_utc'])
        stopped_at = datetime.fromisoformat(fault['stop_requested_at_utc'])
        content_before_fault = first_content_at <= stopped_at
    else:
        content_before_fault = False

    def delta(name, labels):
        return base.counter(after, name, labels) - base.counter(before, name, labels)

    outcomes = {name: delta('arcspot_inference_outcomes_total', {'outcome': name})
                for name in ('success', 'failure', 'cancelled')}
    attempts = {str(p): {name: delta('arcspot_worker_inference_attempts_total',
        {'worker_id': f'llama-{p}', 'outcome': name}) for name in ('success', 'failure', 'cancelled')}
        for p in stream.PORTS}
    stream_error = delta('arcspot_http_requests_total',
        {'streaming': 'true', 'status': 'stream_error'})
    settled = healthy_idle(public_snapshot(after, stream.PORTS))
    task_verified = (observed.get('is_processing') is True and stream.new_active_task(original, observed)
        and fault.get('stopped') is True and fault.get('processing_rechecked') is True
        and fault.get('port') == victim and fault.get('slot_id') == observed.get('id')
        and fault.get('task_id') == observed.get('id_task'))
    wire_valid = stream.assess_wire(trace, payload['request_id'])
    passed = bool(payload.get('stream') is True and task_verified and content_before_fault
        and wire_valid and outcomes == {'success': 0., 'failure': 1., 'cancelled': 0.}
        and attempts[str(victim)] == {'success': 0., 'failure': 1., 'cancelled': 0.}
        and attempts[str(survivor)] == {'success': 0., 'failure': 0., 'cancelled': 0.}
        and stream_error == 1. and settled)
    return dict(request_contract_passed=passed,
        client_observed_contract=wire_valid, content_before_fault=content_before_fault,
        native_task_verified=task_verified, metrics_settled=settled,
        victim_port=victim, http_status=trace.get('http_status'),
        diagnostic_id=trace.get('diagnostic_id'), client_post_calls=trace.get('client_post_calls'),
        request_outcome_deltas=outcomes, worker_attempt_deltas=attempts,
        stream_error_delta=stream_error, event_count=len(frames), fault=fault)


def finalize(project, output, *, client=None, control=None, timeout=30):
    client = client or base.GatewayClient('http://127.0.0.1:8002', '')
    control = control or base.WindowsControl(output / 'finalization-control-io')
    host_before = read(output, 'host-before.json')
    current = control.inspect(stream.PORTS, stream.GATEWAY_PORT)
    if current.get('other_controllers'):
        raise RuntimeError('An older in-flight controller is still running.')
    result = audit_saved_request(output)
    result.update(passed=False, environment_restored=False, finalized_from_saved_evidence=True,
        finalization_started_at_utc=base.utc_now(),
        client_post_calls_during_finalization=0, process_stops_during_finalization=0)
    base.save(output / 'finalization-stream-request-proof.json', result)
    try:
        victim = result['victim_port']
        if not base.identity_same(host_before['gateway'], current['gateway']):
            raise RuntimeError('Gateway process identity differs from the original run.')
        if not all(base.valid_native(current['backends'].get(str(p)), p) for p in stream.PORTS):
            raise RuntimeError('The expected native backend listeners are not both present.')
        baseline = public_snapshot(client.metrics(), stream.PORTS)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snapshot = public_snapshot(client.metrics(), stream.PORTS)
            health_deltas, fresh = fresh_checks(baseline, snapshot)
            availability = client.get('/v1/models/arcspot-chat/availability')
            if fresh and healthy_idle(snapshot) and availability.get('deployments') == dict(
                total=2, healthy=2, degraded=0, unhealthy=0, unknown=0) and (
                availability.get('available_capacity') == 4 and set(availability.get('routable_workers', []))
                == {f'llama-{p}' for p in stream.PORTS}) and all(client.native_ready(p) for p in stream.PORTS):
                slots = {str(p): client.slots(p) for p in stream.PORTS}
                if any(s['is_processing'] for entries in slots.values() for s in entries):
                    time.sleep(.25)
                    continue
                host_after = control.inspect(stream.PORTS, stream.GATEWAY_PORT)
                same_gateway = base.identity_same(host_before['gateway'], host_after['gateway'])
                same_survivor = all(base.identity_same(host_before['backends'][str(p)],
                    host_after['backends'][str(p)]) for p in stream.PORTS if p != victim)
                replaced = not base.identity_same(host_before['backends'][str(victim)],
                                                   host_after['backends'][str(victim)])
                valid_backends = all(base.valid_native(host_after['backends'].get(str(p)),p)
                                     for p in stream.PORTS)
                result.update(environment_restored=bool(same_gateway and same_survivor and replaced
                    and valid_backends), gateway_identity_unchanged=same_gateway,
                    survivor_identity_unchanged=same_survivor, victim_process_replaced=replaced,
                    fresh_health_check_deltas=health_deltas)
                base.save(output / 'finalization-stream-host-after.json', host_after)
                base.save(output / 'finalization-stream-health.json', snapshot)
                base.save(output / 'finalization-stream-availability.json', availability)
                break
            time.sleep(.25)
        if not result['environment_restored']:
            result['restore_error'] = 'Fresh healthy idle capacity and original gateway/survivor identities were not verified.'
    except Exception as exc:
        result['restore_error'] = f'{type(exc).__name__}: {exc}'
    result['passed'] = bool(result['request_contract_passed'] and result['environment_restored'])
    result['finished_at_utc'] = base.utc_now()
    previous = output / 'result.json'
    if previous.exists():
        (output / f'result-before-stream-finalization-{uuid4().hex}.json').write_bytes(previous.read_bytes())
    base.save(previous, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Windows process inspection is required for the live run.')
    project, output = args.project.resolve(), args.run.resolve()
    if not (project / 'app/main.py').is_file() or not output.is_dir() or not output.is_relative_to(
        project / 'results/stream_interruption'):
        parser.error('Provide the ARCSPOT project and an existing stream_interruption run directory.')
    print(f'Auditing saved SSE request: {output}', flush=True)
    try:
        result = finalize(project, output)
    except Exception as exc:
        print(f'Finalization refused: {type(exc).__name__}: {exc}', flush=True)
        return 1
    print(f"Request contract: {result['request_contract_passed']}")
    print(f"Environment restored: {result['environment_restored']}")
    print(f"Streaming interruption passed: {result['passed']}")
    for key in ('restore_error',):
        if result.get(key):
            print(f'{key}: {result[key]}')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
