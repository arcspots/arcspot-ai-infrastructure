"""Interrupt one active native task and verify non-streaming gateway retry.

Windows inspection and interruption use fixed PowerShell commands; restoration
uses a detached native process. One client POST is issued; the controller never
retries it. The selected native backend is restored in finally.
Run only while both backend endpoints are dedicated to this experiment.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4


MODEL = 'Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M'
POWERSHELL = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
[Console]::InputEncoding = [Text.Encoding]::UTF8
$s = [Console]::In.ReadToEnd() | ConvertFrom-Json
function Owner([int]$port) {
    $ids = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if ($ids.Count -eq 0) { return $null }
    if ($ids.Count -ne 1) { throw "Multiple owners on port $port" }
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $($ids[0])"
    if ($null -eq $p) { throw 'Listener disappeared during inspection.' }
    return [ordered]@{ pid = [int]$p.ProcessId; name = $p.Name; command_line = $p.CommandLine;
        creation_utc = $p.CreationDate.ToUniversalTime().ToString('o') }
}
if ($s.operation -eq 'inspect') {
    $backends = @{}
    foreach ($port in $s.ports) { $backends[[string]$port] = Owner ([int]$port) }
    $memory = Get-CimInstance Win32_OperatingSystem
    $others = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match '(?:^|[\\/\s])profile_inflight_failover\.py(?:["\s]|$)' -and
            $_.ProcessId -notin @([int]$s.controller_pid, [int]$s.controller_parent_pid) } |
        Select-Object ProcessId, ParentProcessId, CreationDate)
    [ordered]@{ gateway = (Owner ([int]$s.gateway_port)); backends = $backends; other_controllers = $others;
        available_ram_mib = [math]::Round($memory.FreePhysicalMemory / 1KB);
        llama_executable = (Get-Command llama.exe -ErrorAction Stop).Source } | ConvertTo-Json -Depth 12 -Compress
}
elseif ($s.operation -eq 'stop_task') {
    if ([int]$s.port -notin @(9931,9932)) { throw 'Unexpected backend port.' }
    $live = Owner ([int]$s.port)
    if ($null -eq $live -or $live.pid -ne [int]$s.identity.pid -or
        $live.creation_utc -ne $s.identity.creation_utc -or
        $live.command_line -ne $s.identity.command_line -or $live.name -ne 'llama.exe') {
        throw 'Backend identity changed; refusing to stop it.'
    }
    $slots = Invoke-RestMethod -Uri "http://127.0.0.1:$($s.port)/slots" -TimeoutSec 2
    $active = @($slots | Where-Object { $_.is_processing -eq $true })
    if ($active.Count -ne 1 -or [long]$active[0].id -ne [long]$s.slot_id -or
        [long]$active[0].id_task -ne [long]$s.task_id) {
        [ordered]@{ stopped = $false; reason = 'The same single task is no longer active.' } | ConvertTo-Json -Compress
    }
    else {
        $before = [DateTime]::UtcNow.ToString('o')
        Stop-Process -Id $live.pid -ErrorAction Stop
        [ordered]@{ stopped = $true; pid = $live.pid; port = [int]$s.port;
            stop_requested_at_utc = $before; stop_returned_at_utc = [DateTime]::UtcNow.ToString('o');
            slot_id = $active[0].id; task_id = $active[0].id_task;
            processing_rechecked = $true } | ConvertTo-Json -Depth 8 -Compress
    }
}
else { throw 'Unknown control operation.' }
'''


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class WindowsControl:
    def __init__(self, io_root=None):
        self.io_root = Path(io_root) if io_root else Path(tempfile.gettempdir()) / 'arcspot-process-control'

    def call(self, operation, **values):
        encoded = base64.b64encode(POWERSHELL.encode('utf-16-le')).decode('ascii')
        self.io_root.mkdir(parents=True, exist_ok=True)
        stem = operation + '-' + uuid4().hex
        request_path = self.io_root / (stem + '.input.json')
        stdout_path = self.io_root / (stem + '.stdout.json')
        stderr_path = self.io_root / (stem + '.stderr.log')
        save(request_path, dict(operation=operation, **values))
        # File-backed stdio avoids waiting for EOF on pipes inherited by descendants.
        with request_path.open('rb') as source, stdout_path.open('wb') as stdout, stderr_path.open('wb') as stderr:
            process = subprocess.Popen(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                stdin=source, stdout=stdout, stderr=stderr, close_fds=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                raise RuntimeError(f'Windows helper timed out. Inspect {stderr_path}') from exc
        if process.returncode:
            raise RuntimeError(stderr_path.read_text(encoding='utf-8-sig', errors='replace').strip() or 'Windows control failed.')
        return json.loads(stdout_path.read_text(encoding='utf-8-sig'))

    def inspect(self, ports, gateway_port):
        return self.call('inspect', ports=list(ports), gateway_port=gateway_port,
                         controller_pid=os.getpid(), controller_parent_pid=os.getppid())

    def stop_task(self, port, identity, slot):
        return self.call('stop_task', port=port, identity=identity, slot_id=slot['id'], task_id=slot['id_task'])

    def restore(self, port, before, project, output):
        live = self.inspect((port,), 8002)['backends'].get(str(port))
        if live:
            if not valid_native(live, port):
                raise RuntimeError('Restore port is occupied by an unexpected process.')
            return dict(launched=False, reason='Expected backend already listening.', identity=live)
        environment = os.environ.copy()
        environment.pop('ARCSPOT_ADMIN_TOKEN', None)
        arguments = [before['llama_executable'], 'serve', '-hf', MODEL,
                     '--device','Vulkan0','--gpu-layers','99','--threads','2','--ctx-size','2048',
                     '--predict','128','--host','127.0.0.1','--port',str(port),'--metrics']
        flags = getattr(subprocess,'DETACHED_PROCESS',0) | getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
        with (output/f'restored-{port}.out.log').open('ab',buffering=0) as stdout, (output/f'restored-{port}.err.log').open('ab',buffering=0) as stderr:
            child = subprocess.Popen(arguments, cwd=str(project), env=environment,
                                     stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     close_fds=True, creationflags=flags)
        return dict(launched=True, launcher_pid=child.pid, port=port, requested_at_utc=utc_now())


class GatewayClient:
    def __init__(self, gateway, token):
        self.gateway = gateway.rstrip('/')
        self.token = token

    def http(self, url, *, admin=False, payload=None, timeout=5):
        headers = {'Accept': 'application/json'}
        if admin:
            headers['Authorization'] = 'Bearer ' + self.token
        data = None if payload is None else json.dumps(payload).encode('utf-8')
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(url, data=data, headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read().decode('utf-8')

    def get(self, path):
        return json.loads(self.http(self.gateway + path, admin=path.startswith('/workers/'))[2])

    def metrics(self):
        return self.http(self.gateway + '/metrics')[2]

    def slots(self, port):
        value = json.loads(self.http(f'http://127.0.0.1:{port}/slots', timeout=2)[2])
        if not isinstance(value, list) or not value or any(type(s.get('is_processing')) is not bool for s in value):
            raise RuntimeError(f'Unexpected native slot response on port {port}.')
        return value

    def native_ready(self, port):
        try:
            return json.loads(self.http(f'http://127.0.0.1:{port}/health', timeout=2)[2]).get('status') == 'ok'
        except (OSError, ValueError):
            return False

    def post_once(self, payload):
        started = time.perf_counter()
        trace = {'started_at_utc': utc_now(), 'client_post_calls': 1}
        try:
            status, headers, body = self.http(self.gateway + '/v1/chat/completions', payload=payload, timeout=60)
            headers = {k.lower(): v for k, v in headers.items()}
            trace.update(http_status=status, diagnostic_id=headers.get('x-diagnostic-id'),
                         response_request_id=headers.get('x-request-id'), body=json.loads(body))
        except urllib.error.HTTPError as exc:
            trace.update(http_status=exc.code, error=str(exc), body_text=exc.read().decode('utf-8', errors='replace'))
        except Exception as exc:
            trace.update(http_status=0, error=f'{type(exc).__name__}: {exc}')
        trace.update(elapsed_seconds=time.perf_counter() - started, completed_at_utc=utc_now())
        return trace


def counter(text, name, labels):
    total = 0.0
    for line in text.splitlines():
        match = re.fullmatch(re.escape(name) + r'(?:\{([^}]*)\})?\s+([^\s]+)(?:\s+\d+)?', line)
        if match:
            found = dict(re.findall(r'(\w+)="([^"\\]*)"', match[1] or ''))
            if all(found.get(k) == v for k, v in labels.items()):
                value = float(match[2])
                if not math.isfinite(value):
                    raise ValueError('Non-finite metric sample.')
                total += value
    return total


def identity_same(a, b):
    return bool(a and b and (a['pid'], a['creation_utc']) == (b['pid'], b['creation_utc']))


def valid_native(record, port):
    if not record or record['name'].lower() != 'llama.exe' or MODEL not in record['command_line']:
        return False
    command = record['command_line']
    return all(re.search(pattern, command, re.I) for pattern in (
        rf'--port\s+{port}(?:\s|$)', r'\bserve\b', r'--threads\s+2(?:\s|$)',
        r'--ctx-size\s+2048(?:\s|$)', r'--predict\s+128(?:\s|$)',
        r'--device\s+Vulkan0(?:\s|$)', r'--gpu-layers\s+99(?:\s|$)', r'--host\s+127\.0\.0\.1(?:\s|$)',
    ))


def idle(health, expected):
    workers = health.get('workers', [])
    return (len(workers) == 2 and {w['worker_id'] for w in workers} == set(expected)
            and all(w['active_requests'] == 0 and w['reserved_tokens'] == 0 and w['available_tokens'] == 2048 for w in workers))


def deltas(before, after):
    old = {w['worker_id']: w for w in before['workers']}
    return [{
        'worker_id': w['worker_id'],
        **{key: w[key] - old.get(w['worker_id'], {}).get(key, 0)
           for key in ('total_attempts', 'successful_executions', 'failed_executions')},
    } for w in after['workers']]


def fresh_victim_health(health, victim, not_before):
    if victim is None:
        return True
    worker = next((w for w in health['workers'] if w['worker_id'] == f'llama-{victim}'), {})
    try:
        checked = datetime.fromisoformat(worker['last_checked_at'].replace('Z', '+00:00'))
        return checked >= datetime.fromisoformat(not_before)
    except (KeyError, AttributeError, TypeError, ValueError):
        return False


def find_diagnostics(project, pid, diagnostic_id, explicit_log=None):
    paths = [explicit_log] if explicit_log else list((project / 'logs/services').glob('gateway*.err.log'))
    matches = []
    for path in paths:
        text = path.read_text(encoding='utf-8-sig', errors='replace')
        if explicit_log is None and f'Started server process [{pid}]' not in text:
            continue
        for line in text.splitlines():
            if 'inference_request_completed' in line and diagnostic_id in line:
                event = json.loads(line[line.index('{'):])
                if event.get('diagnostic_id') == diagnostic_id:
                    matches.append(event)
    return matches


def verify_saved_request(output, ports=(9931, 9932)):
    """Audit an existing request without sending HTTP POSTs or stopping processes."""
    def read(name):return json.loads((output / name).read_text(encoding='utf-8-sig'))
    payload = read('request.json')
    response = read('client-response.json')
    fault = read('fault.json')
    candidate = read('fault-candidate.json')
    victim = candidate['port']
    if victim not in ports or fault.get('port') != victim:
        raise ValueError('Fault evidence does not identify an expected native backend.')
    expected = {f'llama-{port}' for port in ports}
    changes = deltas(read('performance-before.json'), read('performance-after-request.json'))
    by_id = {w['worker_id']:w for w in changes}
    victim_id = f'llama-{victim}'
    survivor_ids = expected - {victim_id}
    exact = (set(by_id) == expected and by_id[victim_id]['total_attempts'] == 1
             and by_id[victim_id]['failed_executions'] == 1 and by_id[victim_id]['successful_executions'] == 0
             and all(by_id[w]['total_attempts'] == by_id[w]['successful_executions'] == 1
                     and by_id[w]['failed_executions'] == 0 for w in survivor_ids))
    before_metrics = (output/'metrics-before.prom').read_text(encoding='utf-8-sig')
    after_metrics = (output/'metrics-after-request.prom').read_text(encoding='utf-8-sig')
    outcomes = {o:counter(after_metrics,'arcspot_inference_outcomes_total',{'outcome':o})
                 - counter(before_metrics,'arcspot_inference_outcomes_total',{'outcome':o})
                for o in ('success','failure','cancelled')}
    cleanup = idle(read('health-after-request.json'), expected) and all(counter(after_metrics,n,{}) == 0
        for n in ('arcspot_inference_active_requests','arcspot_inference_waiting_requests'))
    body = response.get('body') or {}
    choices = body.get('choices') or [{}]
    content = choices[0].get('message',{}).get('content','')
    tokens = body.get('usage',{}).get('completion_tokens')
    request_id = payload['request_id']
    valid_response = (payload.get('stream') is False and response.get('client_post_calls') == 1
        and response.get('http_status') == 200 and response.get('response_request_id') == request_id
        and body.get('id') == 'chatcmpl-' + request_id and type(tokens) is int and 0 < tokens <= 128
        and isinstance(content,str) and bool(content.strip()))
    events = read('gateway-diagnostic.json')
    diagnostic_id = response.get('diagnostic_id')
    diagnostic = (bool(diagnostic_id) and len(events) == 1 and events[0].get('diagnostic_id') == diagnostic_id
        and events[0].get('streaming') is False and events[0].get('outcome') == 'success'
        and events[0].get('worker_id') in survivor_ids)
    slot = candidate['slot']
    baseline = read('native-slots-before.json')[str(victim)]
    old = next(s for s in baseline if s['id'] == slot['id'])
    live_task = (slot.get('is_processing') is True and slot.get('id_task') != old.get('id_task')
        and fault.get('slot_id') == slot.get('id') and fault.get('task_id') == slot.get('id_task')
        and fault.get('stopped') is True and fault.get('processing_rechecked') is True)
    functional = bool(live_task and exact and valid_response and cleanup
                      and outcomes == {'success':1.,'failure':0.,'cancelled':0.})
    return dict(fault=fault,victim_port=victim,attempt_deltas=changes,http_status=response.get('http_status'),
                diagnostic_id=diagnostic_id,client_elapsed_seconds=response.get('elapsed_seconds'),
                functional_failover_passed=functional,diagnostic_proof_passed=bool(diagnostic),
                reservations_released=cleanup,request_outcome_deltas=outcomes)


def finalize_existing_run(project, output, client, control, *, ports=(9931,9932), gateway_port=8002, restore_timeout=90):
    """Finalize saved evidence, reusing an already healthy replacement backend."""
    before = json.loads((output/'host-before.json').read_text(encoding='utf-8-sig'))
    current = control.inspect(ports,gateway_port)
    if current.get('other_controllers'):
        raise RuntimeError('Another in-flight controller is still running. Stop the stuck controller before finalizing.')
    result = dict(passed=False,environment_restored=False,finalized_from_saved_evidence=True,
                  client_post_calls_during_finalization=0,process_stops_during_finalization=0,
                  finalization_started_at_utc=utc_now())
    result.update(verify_saved_request(output,ports))
    save(output/'finalization-request-proof.json',result)
    victim = result['victim_port']
    try:
        print('Saved request evidence verified. Verifying the recovered pool.',flush=True)
        restore_not_before = utc_now()
        action = control.restore(victim,before,project,output)
        save(output/'finalization-restore-action.json',action)
        deadline = time.monotonic() + restore_timeout
        while time.monotonic() < deadline:
            health = client.get('/workers/health')
            availability = client.get('/v1/models/arcspot-chat/availability')
            if (all(client.native_ready(p) for p in ports) and idle(health,{f'llama-{p}' for p in ports})
                and all(w['status'] == 'HEALTHY' for w in health['workers'])
                and fresh_victim_health(health,victim,restore_not_before)
                and availability.get('available_capacity') == 4):
                after = control.inspect(ports,gateway_port)
                same_gateway = identity_same(before['gateway'],after['gateway'])
                same_survivor = all(identity_same(before['backends'][str(p)],after['backends'][str(p)]) for p in ports if p != victim)
                replaced = not identity_same(before['backends'][str(victim)],after['backends'][str(victim)])
                native_ok = all(valid_native(after['backends'].get(str(p)),p) for p in ports)
                result.update(environment_restored=bool(same_gateway and same_survivor and replaced and native_ok),
                              gateway_identity_unchanged=same_gateway,survivor_identity_unchanged=same_survivor,
                              victim_process_replaced=replaced)
                save(output/'finalization-host-after.json',after)
                save(output/'finalization-health.json',health)
                save(output/'finalization-availability.json',availability)
                break
            time.sleep(.25)
        if not result['environment_restored']:
            result['restore_error']='Recovered pool or original process identities could not be verified.'
    except Exception as exc:
        result['restore_error']=f'{type(exc).__name__}: {exc}'
    result['passed']=bool(result['functional_failover_passed'] and result['diagnostic_proof_passed'] and result['environment_restored'])
    result['finished_at_utc']=utc_now()
    original=output/'result.json'
    if original.exists():
        (output/('result-before-finalization-'+uuid4().hex+'.json')).write_bytes(original.read_bytes())
    save(original,result)
    return result


def run_experiment(project, output, client, control, *, ports=(9931, 9932), gateway_port=8002,
                   poll_interval=.05, monitor_timeout=30, restore_timeout=90, gateway_log=None):
    output.mkdir(parents=True, exist_ok=False)
    expected = {f'llama-{port}' for port in ports}
    result = {'passed': False, 'functional_failover_passed': False, 'environment_restored': False,
              'started_at_utc': utc_now(), 'scope': 'One non-streaming client request; active native task interruption.'}
    victim = None
    before_host = None
    job = None
    done = threading.Event()
    response = {}
    observations = []
    try:
        before_host = control.inspect(ports, gateway_port)
        save(output / 'host-before.json', before_host)
        if before_host.get('other_controllers'):
            raise RuntimeError('Another in-flight controller is already running.')
        if not before_host['gateway'] or before_host['available_ram_mib'] < 1024:
            raise RuntimeError('Gateway is absent or less than 1 GiB RAM is available for the controller.')
        for port in ports:
            if not valid_native(before_host['backends'].get(str(port)), port):
                raise RuntimeError(f'Unexpected native process or launch parameters on port {port}.')
        health = client.get('/workers/health')
        if not idle(health, expected) or any(w['status'] != 'HEALTHY' for w in health['workers']):
            raise RuntimeError('Both expected workers must be healthy, idle and have their full token budget.')
        slots_before = {port: client.slots(port) for port in ports}
        if any(s['is_processing'] for slots in slots_before.values() for s in slots):
            raise RuntimeError('Native tasks are already running; dedicated idle backends are required.')
        metrics_before = client.metrics()
        for name in ('arcspot_inference_active_requests', 'arcspot_inference_waiting_requests'):
            if counter(metrics_before, name, {}) != 0:
                raise RuntimeError('Gateway has active or waiting requests.')
        perf_before = client.get('/workers/performance')
        if any(w.get('consecutive_failures', 0) != 0 for w in perf_before['workers']):
            raise RuntimeError('A worker has prior consecutive inference failures. Validate a successful two-worker load before repeating this experiment.')
        save(output / 'health-before.json', health)
        save(output / 'performance-before.json', perf_before)
        save(output / 'native-slots-before.json', slots_before)
        (output / 'metrics-before.prom').write_text(metrics_before, encoding='utf-8')
        request_id = 'inflight-' + uuid4().hex
        payload = dict(model='arcspot-chat', stream=False, max_tokens=128, temperature=0,
                       request_id=request_id, messages=[dict(role='user', content=(
                           f'Experiment {request_id}. Write the integers from 1 to 2000, separated by commas. '
                           'Continue the sequence until the output budget is reached. Do not add explanations.'))])
        save(output / 'request.json', payload)
        def send():
            try:
                response.update(client.post_once(payload))
            except Exception as exc:
                response.update(http_status=0, error=f'{type(exc).__name__}: {exc}')
            finally:
                done.set()
        job = threading.Thread(target=send, daemon=True, name='single-inflight-client')
        job.start()
        started = time.monotonic()
        while not done.is_set() and time.monotonic() - started < monitor_timeout:
            current = {port: client.slots(port) for port in ports}
            active = [(port, slot) for port, slots in current.items() for slot in slots if slot['is_processing']]
            observations.append({'observed_at_utc': utc_now(), 'elapsed_seconds': time.monotonic()-started,
                                 'slots': {port: [{k: s.get(k) for k in ('id', 'id_task', 'is_processing')}
                                                  for s in slots] for port, slots in current.items()}})
            if len(active) > 1:
                raise RuntimeError('More than one native task is active; refusing fault injection.')
            if active and not done.is_set():
                port, slot = active[0]
                old_slot = next(s for s in slots_before[port] if s['id'] == slot['id'])
                if slot.get('id_task') is None or slot['id_task'] == old_slot.get('id_task'):
                    raise RuntimeError('Active native task identity is not new.')
                in_progress = client.get('/workers/health')
                assigned = {w['worker_id']: w['active_requests'] for w in in_progress['workers']}
                if sum(assigned.values()) != 1 or assigned.get(f'llama-{port}') != 1:
                    raise RuntimeError('Native processing does not match one assigned gateway request.')
                if done.is_set():
                    break
                victim = port
                save(output / 'fault-candidate.json', dict(port=port, slot=slot, gateway_health=in_progress))
                fault = control.stop_task(port, before_host['backends'][str(port)], slot)
                save(output / 'fault.json', fault)
                result['fault'] = fault
                result['victim_port'] = port
                print(f'Fault stopped backend {port}: {bool(fault.get("stopped"))}', flush=True)
                break
            time.sleep(poll_interval)
        save(output / 'slot-observations.json', observations)
        print('Waiting for the single gateway response.',flush=True)
        if not done.wait(65):
            raise RuntimeError('The single client request did not finish within its deadline.')
        save(output / 'client-response.json', response)
        print(f"Client response received: HTTP {response.get('http_status')}",flush=True)
        perf_after = client.get('/workers/performance')
        health_after = client.get('/workers/health')
        metrics_after = client.metrics()
        save(output / 'performance-after-request.json', perf_after)
        save(output / 'health-after-request.json', health_after)
        (output / 'metrics-after-request.prom').write_text(metrics_after, encoding='utf-8')
        changes = deltas(perf_before, perf_after)
        save(output / 'attempt-deltas.json', changes)
        result['attempt_deltas'] = changes
        with (output / 'attempt-deltas.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                'worker_id', 'total_attempts', 'successful_executions', 'failed_executions',
            ])
            writer.writeheader()
            writer.writerows(changes)
        victim_id = f'llama-{victim}'
        survivor_ids = expected - {victim_id}
        by_id = {w['worker_id']: w for w in changes}
        exact_attempts = (victim is not None and set(by_id) == expected
            and by_id[victim_id]['total_attempts'] == by_id[victim_id]['failed_executions'] == 1
            and by_id[victim_id]['successful_executions'] == 0
            and all(by_id[w]['total_attempts'] == by_id[w]['successful_executions'] == 1 and by_id[w]['failed_executions'] == 0 for w in survivor_ids))
        body = response.get('body') or {}
        content = body.get('choices', [{}])[0].get('message', {}).get('content', '')
        tokens = body.get('usage', {}).get('completion_tokens')
        valid_response = (response.get('http_status') == 200 and response.get('client_post_calls') == 1
            and response.get('response_request_id') == request_id and body.get('id') == 'chatcmpl-' + request_id
            and isinstance(content, str) and bool(content.strip()) and type(tokens) is int and 0 < tokens <= 128)
        outcome_deltas = {outcome: counter(metrics_after, 'arcspot_inference_outcomes_total', {'outcome':outcome})
                          - counter(metrics_before, 'arcspot_inference_outcomes_total', {'outcome':outcome})
                          for outcome in ('success','failure','cancelled')}
        result['request_outcome_deltas'] = outcome_deltas
        diagnostic_id = response.get('diagnostic_id')
        diagnostic_events = find_diagnostics(project, before_host['gateway']['pid'], diagnostic_id, gateway_log) if diagnostic_id else []
        save(output / 'gateway-diagnostic.json', diagnostic_events)
        diagnostic_proof = (len(diagnostic_events) == 1 and diagnostic_events[0]['outcome'] == 'success'
            and diagnostic_events[0]['streaming'] is False and diagnostic_events[0]['worker_id'] in survivor_ids)
        cleanup = idle(health_after, expected) and all(counter(metrics_after, n, {}) == 0
            for n in ('arcspot_inference_active_requests','arcspot_inference_waiting_requests'))
        result.update(http_status=response.get('http_status'), diagnostic_id=diagnostic_id,
                      client_elapsed_seconds=response.get('elapsed_seconds'),
                      reservations_released=cleanup, diagnostic_proof_passed=diagnostic_proof)
        result['functional_failover_passed'] = bool(result.get('fault',{}).get('stopped')
            and result.get('fault',{}).get('processing_rechecked') is True and exact_attempts
            and valid_response and outcome_deltas == {'success':1.0,'failure':0.0,'cancelled':0.0} and cleanup)
        if not result['functional_failover_passed']:
            result['validation_note'] = 'The complete in-flight retry contract was not observed. A finished or missed task is not a pass.'
        save(output/'request-result.json',result)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        save(output / 'slot-observations.json', observations)
        if job is not None and job.is_alive():
            done.wait(65)
        if response:
            save(output / 'client-response.json', response)
        try:
            restore_not_before = None
            if victim is not None:
                restore_not_before = utc_now()
                result['restoration_check_not_before_utc'] = restore_not_before
                print(f'Restoring or reusing backend {victim}.',flush=True)
                restore_action = control.restore(victim, before_host, project, output)
                save(output / 'restore-action.json', restore_action)
            print('Verifying fresh worker health and recovered capacity.',flush=True)
            # A refused preflight has not changed any process or sent a request.
            deadline = time.monotonic() + (restore_timeout if job is not None else 0)
            while time.monotonic() < deadline:
                final_health = client.get('/workers/health')
                availability = client.get('/v1/models/arcspot-chat/availability')
                if (all(client.native_ready(port) for port in ports) and idle(final_health, expected)
                    and all(w['status'] == 'HEALTHY' for w in final_health['workers'])
                    and fresh_victim_health(final_health, victim, restore_not_before)
                    and availability.get('available_capacity') == 4):
                    after_host = control.inspect(ports, gateway_port)
                    same_gateway = identity_same(before_host['gateway'], after_host['gateway'])
                    same_survivors = all(identity_same(before_host['backends'][str(port)], after_host['backends'][str(port)])
                                         for port in ports if port != victim)
                    native_identities = all(valid_native(after_host['backends'].get(str(port)), port) for port in ports)
                    replaced = (victim is not None and not identity_same(before_host['backends'][str(victim)], after_host['backends'][str(victim)]))
                    replacement_ok = not result.get('fault',{}).get('stopped') or replaced
                    result.update(environment_restored=bool(same_gateway and same_survivors and native_identities and replacement_ok),
                                  victim_process_replaced=replaced,
                                  gateway_identity_unchanged=same_gateway, survivor_identity_unchanged=same_survivors)
                    save(output / 'host-after.json', after_host)
                    save(output / 'health-restored.json', final_health)
                    save(output / 'availability-restored.json', availability)
                    break
                time.sleep(.25)
            if job is None:
                result['restoration_not_needed'] = 'Preflight refused before any client request or process termination.'
            elif not result['environment_restored']:
                result['restore_error'] = 'Healthy idle capacity four was not restored with unchanged gateway and survivor identities.'
        except Exception as exc:
            result['restore_error'] = f'{type(exc).__name__}: {exc}'
        result['passed'] = bool(result['functional_failover_passed'] and result.get('diagnostic_proof_passed') and result['environment_restored'])
        result['finished_at_utc'] = utc_now()
        save(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--finalize-run', type=Path, help='Audit/finalize an existing run without a new client POST or fault.')
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Real process control is Windows-only.')
    project = args.project.resolve()
    if not (project / 'app/main.py').is_file():
        parser.error('--project must point to ARCSPOT.')
    token = os.environ.get('ARCSPOT_ADMIN_TOKEN', '')
    if not token:
        parser.error('Use the PowerShell session that started the multi-worker gateway.')
    output = args.finalize_run.resolve() if args.finalize_run else project / 'results/inflight_failover' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if args.finalize_run and (not output.is_dir() or not output.is_relative_to(project/'results/inflight_failover')):
        parser.error('--finalize-run must point to an existing results/inflight_failover run in this project.')
    print('Finalizing saved evidence; no new POST or process stop.' if args.finalize_run else 'One client request; native task interruption; automatic backend restore.', flush=True)
    print(f'Results: {output}', flush=True)
    client=GatewayClient('http://127.0.0.1:8002',token)
    control=WindowsControl(output/'control-io')
    result = finalize_existing_run(project,output,client,control) if args.finalize_run else run_experiment(project,output,client,control)
    for row in result.get('attempt_deltas', []):
        print(f"{row['worker_id']}: attempts={row['total_attempts']}, successful={row['successful_executions']}, failed={row['failed_executions']}")
    print(f"HTTP status: {result.get('http_status')}")
    print(f"Gateway PID unchanged: {result.get('gateway_identity_unchanged', False)}")
    print(f"Environment restored: {result['environment_restored']}")
    print(f"In-flight failover passed: {result['passed']}")
    for key in ('error','validation_note','restore_error'):
        if result.get(key):print(f'{key}: {result[key]}')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
