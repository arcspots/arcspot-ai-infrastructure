"""Finalize a saved ARCSPOT in-flight run using public GET endpoints only.

Requires the installed controller correction with verify_saved_request and
file-backed WindowsControl. Does not create credentials, run inference,
stop processes or launch a native backend. Standard library only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4


def load_controller(project):
    path = project / 'scripts/profile_inflight_failover.py'
    spec = importlib.util.spec_from_file_location('arcspot_saved_inflight_controller', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'verify_saved_request'):
        raise RuntimeError('Install the in-flight controller correction first.')
    return module


def metric(text, name, labels, *, absent=None):
    """Read exactly one finite series; never treat a missing gauge as zero."""
    values = []
    for line in text.splitlines():
        match = re.fullmatch(re.escape(name) + r'(?:\{([^}]*)\})?\s+([^\s]+)(?:\s+\d+)?', line)
        if not match:
            continue
        found = dict(re.findall(r'(\w+)="([^"\\]*)"', match[1] or ''))
        if found == labels:
            values.append(float(match[2]))
    if not values and absent is not None:
        return absent
    if len(values) != 1 or not math.isfinite(values[0]):
        raise ValueError(f'Missing, duplicate or non-finite metric: {name} {labels}')
    return values[0]


def public_snapshot(text, ports):
    workers = []
    for port in ports:
        worker = f'llama-{port}'
        labels = {'worker': worker, 'provider': 'llama_cpp'}
        values = {field: metric(text, 'arcspot_worker_' + suffix, labels)
            for field, suffix in (
                ('health_status', 'health_status'),
                ('health_failures', 'health_consecutive_failures'),
                ('active_requests', 'active_requests'),
                ('max_concurrency', 'max_concurrency'),
                ('available_capacity', 'available_capacity'),
                ('token_capacity', 'token_capacity'),
                ('reserved_tokens', 'reserved_tokens'),
                ('available_tokens', 'available_tokens'),
            )}
        successes = metric(text, 'arcspot_worker_health_checks_total', dict(labels, result='success'))
        failures = metric(text, 'arcspot_worker_health_checks_total', dict(labels, result='failure'), absent=0.)
        if any(n < 0 or not n.is_integer() for n in (successes, failures)):
            raise ValueError('Invalid health-check counter.')
        workers.append(dict(worker_id=worker, **values, successful_health_checks=successes,
                            failed_health_checks=failures))
    return dict(workers=workers,
        active_requests=metric(text, 'arcspot_inference_active_requests', {}),
        waiting_requests=metric(text, 'arcspot_inference_waiting_requests', {}))


def healthy_idle(snapshot):
    expected = dict(health_status=1., health_failures=0., active_requests=0.,
                    max_concurrency=2., available_capacity=2., token_capacity=2048.,
                    reserved_tokens=0., available_tokens=2048.)
    return (snapshot['active_requests'] == snapshot['waiting_requests'] == 0
            and all(all(worker[key] == value for key, value in expected.items())
                    for worker in snapshot['workers']))


def fresh_checks(before, after):
    old = {w['worker_id']: w for w in before['workers']}
    # One check might already be running at the baseline scrape. A monitor runs
    # checks serially, so two subsequent successes prove a check started later.
    changes = [dict(worker_id=w['worker_id'],
        successful_health_checks=w['successful_health_checks'] - old[w['worker_id']]['successful_health_checks'],
        failed_health_checks=w['failed_health_checks'] - old[w['worker_id']]['failed_health_checks'])
        for w in after['workers']]
    return changes, all(w['successful_health_checks'] >= 2 and w['failed_health_checks'] == 0 for w in changes)


def finalize(project, output, controller, client, control, *, ports=(9931, 9932), gateway_port=8002,
             timeout=30, poll_interval=.25):
    host_before = json.loads((output / 'host-before.json').read_text(encoding='utf-8-sig'))
    current = control.inspect(ports, gateway_port)
    if current.get('other_controllers'):
        raise RuntimeError('Stop the old in-flight Python controller before finalizing.')
    proof = controller.verify_saved_request(output, ports)
    result = dict(proof, passed=False, environment_restored=False,
        finalized_from_saved_evidence=True, finalization_method='public-get-endpoints',
        finalization_started_at_utc=controller.utc_now(),
        client_post_calls_during_finalization=0, process_stops_during_finalization=0,
        native_launches_during_finalization=0,
        fresh_health_proof='At least two new successful monitor checks per worker; no new failed checks.')
    controller.save(output / 'finalization-public-request-proof.json', result)
    try:
        victim = result['victim_port']
        if not controller.identity_same(host_before['gateway'], current['gateway']):
            raise RuntimeError('Gateway identity changed since the original request.')
        if not all(controller.valid_native(current['backends'].get(str(p)), p) for p in ports):
            raise RuntimeError('An expected native listener is absent or has unexpected launch parameters. No service was started.')
        print('Saved request audited. Waiting for fresh public worker health checks.', flush=True)
        baseline_text = client.metrics()
        baseline = public_snapshot(baseline_text, ports)
        controller.save(output / 'finalization-public-host-before.json', current)
        (output / 'finalization-public-metrics-before.prom').write_text(baseline_text, encoding='utf-8')
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            text = client.metrics()
            snapshot = public_snapshot(text, ports)
            changes, fresh = fresh_checks(baseline, snapshot)
            if any(w['successful_health_checks'] < 0 or w['failed_health_checks'] != 0 for w in changes):
                raise RuntimeError('Health counters reset or a new health check failed during finalization.')
            (output / 'finalization-public-metrics-after.prom').write_text(text, encoding='utf-8')
            controller.save(output / 'finalization-public-health.json', dict(snapshot, health_check_deltas=changes))
            if healthy_idle(snapshot) and fresh:
                gateway_health = client.get('/health')
                availability = client.get('/v1/models/arcspot-chat/availability')
                controller.save(output / 'finalization-public-gateway-health.json', gateway_health)
                controller.save(output / 'finalization-public-availability.json', availability)
                pool_ok = (gateway_health.get('status') == 'ok' and gateway_health.get('provider') == 'llama_cpp'
                    and availability.get('model') == 'arcspot-chat' and availability.get('status') == 'available'
                    and availability.get('available_capacity') == 4
                    and availability.get('deployments') == dict(total=2, healthy=2, degraded=0, unhealthy=0, unknown=0)
                    and set(availability.get('routable_workers', [])) == {f'llama-{p}' for p in ports})
                native_ready = all(client.native_ready(p) for p in ports)
                slots = {str(p): client.slots(p) for p in ports}
                controller.save(output / 'finalization-public-native-slots.json', slots)
                native_idle = all(not s['is_processing'] for entries in slots.values() for s in entries)
                after = control.inspect(ports, gateway_port)
                controller.save(output / 'finalization-public-host-after.json', after)
                same_gateway = controller.identity_same(host_before['gateway'], after['gateway'])
                same_survivor = all(controller.identity_same(host_before['backends'][str(p)], after['backends'][str(p)])
                                    for p in ports if p != victim)
                replaced = not controller.identity_same(host_before['backends'][str(victim)], after['backends'][str(victim)])
                native_ok = all(controller.valid_native(after['backends'].get(str(p)), p) for p in ports)
                result.update(gateway_identity_unchanged=same_gateway, survivor_identity_unchanged=same_survivor,
                    victim_process_replaced=replaced, health_check_deltas=changes,
                    environment_restored=bool(pool_ok and native_ready and native_idle and same_gateway
                                              and same_survivor and replaced and native_ok))
                break
            time.sleep(poll_interval)
        if not result['environment_restored']:
            result['restore_error'] = 'Fresh healthy idle capacity four and original process identities were not all verified.'
    except Exception as exc:
        result['restore_error'] = f'{type(exc).__name__}: {exc}'
    result['passed'] = bool(result['functional_failover_passed'] and result['diagnostic_proof_passed']
                            and result['environment_restored'])
    result['finished_at_utc'] = controller.utc_now()
    path = output / 'result.json'
    if path.exists():
        (output / ('result-before-public-finalization-' + uuid4().hex + '.json')).write_bytes(path.read_bytes())
    controller.save(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Windows process identity inspection is required on the real host.')
    project = args.project.resolve()
    output = args.run.resolve()
    if not (project / 'app/main.py').is_file():
        parser.error('--project must point to ARCSPOT.')
    if not output.is_dir() or not output.is_relative_to(project / 'results/inflight_failover'):
        parser.error('--run must point to an existing results/inflight_failover directory in this project.')
    controller = load_controller(project)
    print('Public finalization: GET requests only; no credential or service restart.', flush=True)
    print(f'Results: {output}', flush=True)
    try:
        result = finalize(project, output, controller, controller.GatewayClient('http://127.0.0.1:8002', ''),
                          controller.WindowsControl(output / 'public-control-io'))
    except Exception as exc:
        print(f'Finalization refused: {type(exc).__name__}: {exc}', flush=True)
        return 1
    for row in result.get('attempt_deltas', []):
        print(f"{row['worker_id']}: attempts={row['total_attempts']}, successful={row['successful_executions']}, failed={row['failed_executions']}")
    print(f"HTTP status: {result.get('http_status')}")
    print(f"Gateway PID unchanged: {result.get('gateway_identity_unchanged', False)}")
    print(f"Environment restored: {result['environment_restored']}")
    print(f"In-flight failover passed: {result['passed']}")
    if result.get('restore_error'):
        print(result['restore_error'])
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
