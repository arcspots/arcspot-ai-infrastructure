"""Controller regressions using the real gateway and local native HTTP fixtures."""
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import uvicorn
from app.main import app
from scripts import profile_inflight_failover as probe


TOKEN = 'inflight-fixture-admin-token-' + 'a' * 40


@contextmanager
def native_fixture():
    state = {
        'online': True,
        'active': False,
        'task': 0,
        'epoch': 0,
        'posts': 0,
        'completion_allowed': threading.Event(),
    }
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True
        def log_message(self, *args): pass
        def reply(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_GET(self):
            if self.path == '/health':
                self.reply(200 if state['online'] else 503, {'status': 'ok' if state['online'] else 'unavailable'})
            elif self.path == '/slots':
                self.reply(200, [{'id': 0, 'id_task': state['task'], 'is_processing': state['active']}])
            else:self.reply(404, {})
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/apply-template':
                self.reply(200, {'prompt': json.dumps(request['messages'])}); return
            if self.path == '/tokenize':
                self.reply(200, {'tokens': list(range(56))}); return
            if self.path != '/v1/chat/completions':
                self.reply(404, {}); return
            state['posts'] += 1
            if not state['online']:
                self.reply(503, {}); return
            state['active'] = True; state['task'] += 1; epoch = state['epoch']
            deadline = time.monotonic() + 15
            try:
                while True:
                    if not state['online'] or state['epoch'] != epoch:
                        try:self.connection.shutdown(socket.SHUT_RDWR)
                        except OSError:pass
                        self.connection.close(); return
                    if state['completion_allowed'].is_set():
                        break
                    if time.monotonic() >= deadline:
                        self.reply(504, {'error': 'Fixture completion was not released.'})
                        return
                    state['completion_allowed'].wait(.01)
                self.reply(200, {'model': 'Qwen2.5-0.5B-Instruct',
                    'choices': [{'message': {'role': 'assistant', 'content': '1,2,3,4'}, 'finish_reason': 'length'}],
                    'usage': {'prompt_tokens': 56, 'completion_tokens': 16, 'total_tokens': 72}})
            finally:state['active'] = False
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler); server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval':.01}, daemon=True); thread.start()
    try:yield server.server_port, state
    finally:
        state['completion_allowed'].set()
        server.shutdown(); server.server_close(); thread.join(timeout=2)


class FixtureControl:
    def __init__(self, states, gateway_port):
        self.states = states; self.gateway_port = gateway_port
        self.pids = {p: p + 100000 for p in states}; self.stops = 0; self.restores = 0
        self.refuse = False; self.fail_restore = False
    def inspect(self, ports, gateway_port):
        return {'gateway': {'pid':os.getpid(), 'creation_utc':'gateway-original', 'name':'python.exe'},
            'available_ram_mib': 2048, 'llama_executable':'fixture-llama.exe',
            'backends': {str(p): (dict(pid=self.pids[p], creation_utc=str(self.pids[p]), name='llama.exe',
                command_line=f'llama.exe serve -hf {probe.MODEL} --device Vulkan0 --gpu-layers 99 --threads 2 --ctx-size 2048 --predict 128 --host 127.0.0.1 --port {p} --metrics')
                if self.states[p]['online'] else None) for p in ports}}
    def stop_task(self, port, identity, slot):
        self.stops += 1
        if self.refuse:
            self.states[port]['completion_allowed'].set()
            return {'stopped':False, 'reason':'Task already finished.'}
        assert self.states[port]['active']
        assert self.states[port]['task'] == slot['id_task']
        self.states[port]['online'] = False; self.states[port]['epoch'] += 1
        for state in self.states.values():
            state['completion_allowed'].set()
        return {'stopped':True, 'port':port, 'pid':identity['pid'], 'processing_rechecked':True,
                'slot_id':slot['id'], 'task_id':slot['id_task']}
    def restore(self, port, before, project, output):
        self.restores += 1
        if self.fail_restore:raise RuntimeError('Injected restore failure')
        if not self.states[port]['online']:self.pids[port] += 1
        self.states[port]['online'] = True
        return {'launched':True}


@pytest.fixture
def lab(monkeypatch, tmp_path):
    with native_fixture() as a, native_fixture() as b:
        ports = (a[0], b[0]); states = {a[0]:a[1], b[0]:b[1]}
        workers = [dict(worker_id=f'llama-{p}', provider='llama_cpp', max_concurrency=2,
            token_capacity=2048, provider_options=dict(base_url=f'http://127.0.0.1:{p}/v1', model='Qwen2.5-0.5B-Instruct'),
            runtime_options=dict(health_interval_seconds=.05, health_timeout_seconds=2, health_failure_threshold=2),
            models=[dict(id='arcspot-chat',model_name='Qwen2.5-0.5B-Instruct',
                         capabilities=dict(streaming=True,max_context_tokens=2048,max_output_tokens=128))]) for p in ports]
        monkeypatch.setenv('ARCSPOT_WORKERS_JSON', json.dumps(workers))
        monkeypatch.setenv('ARCSPOT_MAX_CONCURRENCY','4')
        monkeypatch.setenv('ARCSPOT_ADMIN_TOKEN',TOKEN)
        monkeypatch.setenv('ARCSPOT_RATE_LIMIT_CAPACITY','200')
        log = tmp_path/'gateway.err.log'
        handler = logging.FileHandler(log, encoding='utf-8')
        logger = logging.getLogger('uvicorn.error'); old_level = logger.level
        logger.addHandler(handler); logger.setLevel(logging.INFO)
        listener = socket.socket(); listener.bind(('127.0.0.1',0)); listener.listen(128)
        port = listener.getsockname()[1]
        config = uvicorn.Config(app, host='127.0.0.1',port=port,log_config=None,access_log=False,lifespan='on')
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run,kwargs={'sockets':[listener]},daemon=True);thread.start()
        try:
            deadline = time.monotonic()+5
            while not server.started and time.monotonic()<deadline:time.sleep(.01)
            assert server.started
            control=FixtureControl(states,port)
            client=probe.GatewayClient(f'http://127.0.0.1:{port}',TOKEN)
            expected = {f'llama-{p}' for p in ports}
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                health = client.get('/workers/health')
                if (probe.idle(health, expected)
                        and all(worker['status'] == 'HEALTHY' for worker in health['workers'])):
                    break
                time.sleep(.01)
            else:
                pytest.fail('Fixture workers did not reach healthy idle state.')
            yield dict(project=tmp_path,output=tmp_path/'run',client=client,control=control,ports=ports,
                       gateway_port=port,poll_interval=.005,monitor_timeout=5,restore_timeout=5,gateway_log=log)
        finally:
            for s in states.values():
                s['online']=True
                s['completion_allowed'].set()
            server.should_exit=True;thread.join(timeout=5);listener.close()
            logger.removeHandler(handler);handler.close();logger.setLevel(old_level)
            assert not thread.is_alive()


def test_real_gateway_retries_after_active_native_connection_is_interrupted(lab):
    result=probe.run_experiment(**lab)
    assert result['passed'] is True, result
    assert result['environment_restored'] is True
    assert result['gateway_identity_unchanged'] is True
    assert result['reservations_released'] is True
    assert result['request_outcome_deltas']=={'success':1,'failure':0,'cancelled':0}
    assert sorted((d['total_attempts'],d['successful_executions'],d['failed_executions']) for d in result['attempt_deltas'])==[(1,0,1),(1,1,0)]
    assert lab['control'].stops==lab['control'].restores==1
    response=json.loads((lab['output']/'client-response.json').read_text())
    assert response['client_post_calls']==1 and response['http_status']==200


def test_finished_or_unobserved_task_is_not_a_failover_pass(lab, monkeypatch):
    original=lab['client'].slots
    def idle_slots(port):
        lab['control'].states[port]['completion_allowed'].set()
        return [dict(s,is_processing=False) for s in original(port)]
    monkeypatch.setattr(lab['client'],'slots',idle_slots)
    result=probe.run_experiment(**lab)
    assert result['passed'] is False
    assert result['environment_restored'] is True
    assert lab['control'].stops==lab['control'].restores==0


def test_active_task_waits_for_delayed_fault_verification(lab, monkeypatch):
    original = lab['client'].get

    def delayed_health(path):
        if path == '/workers/health' and any(
                state['active'] for state in lab['control'].states.values()):
            time.sleep(.35)
        return original(path)

    monkeypatch.setattr(lab['client'], 'get', delayed_health)
    result = probe.run_experiment(**lab)
    assert result['passed'] is True, result
    assert lab['control'].stops == lab['control'].restores == 1


def test_rejected_request_preserves_empty_attempt_evidence(lab, monkeypatch):
    monkeypatch.setattr(lab['client'], 'post_once', lambda payload: {
        'http_status': 503,
        'client_post_calls': 1,
        'body': {'detail': 'No worker available.'},
    })
    result = probe.run_experiment(**lab)
    assert result['passed'] is False
    assert result['attempt_deltas'] == []
    assert 'error' not in result, result
    assert result['environment_restored'] is True
    assert lab['control'].stops == lab['control'].restores == 0
    assert (lab['output'] / 'attempt-deltas.csv').read_text().splitlines() == [
        'worker_id,total_attempts,successful_executions,failed_executions'
    ]


def test_restore_failure_preserves_retry_evidence_but_fails_the_experiment(lab):
    lab['control'].fail_restore=True
    result=probe.run_experiment(**lab)
    assert result['functional_failover_passed'] is True, result
    assert result['passed'] is False and result['environment_restored'] is False
    assert 'Injected restore failure' in result['restore_error']
    assert (lab['output']/'result.json').is_file()


def test_refused_fresh_task_check_does_not_claim_fault_injection(lab):
    lab['control'].refuse=True
    result=probe.run_experiment(**lab)
    assert result['passed'] is False and result['functional_failover_passed'] is False
    assert result['environment_restored'] is True
    assert result['fault']['stopped'] is False


def test_unexpected_inference_traffic_invalidates_exact_attempt_proof(lab,monkeypatch):
    original=lab['client'].get;performance_reads=0
    def altered(path):
        nonlocal performance_reads
        value=original(path)
        if path=='/workers/performance':
            performance_reads+=1
            if performance_reads==2:
                value['workers'][0]['total_attempts']+=1
                value['workers'][0]['successful_executions']+=1
        return value
    monkeypatch.setattr(lab['client'],'get',altered)
    result=probe.run_experiment(**lab)
    assert result['passed'] is False and result['functional_failover_passed'] is False
    assert result['environment_restored'] is True


def test_busy_native_preflight_sends_no_request_and_stops_no_process(lab,monkeypatch):
    original=lab['client'].slots
    monkeypatch.setattr(lab['client'],'slots',lambda port:[dict(s,is_processing=True) for s in original(port)])
    result=probe.run_experiment(**lab)
    assert result['passed'] is False
    assert 'already running' in result['error']
    assert lab['control'].stops==lab['control'].restores==0
    assert all(s['posts']==0 for s in lab['control'].states.values())


def test_prior_consecutive_failures_require_successful_load_before_repeat(lab,monkeypatch):
    original=lab['client'].get
    def prior_failure(path):
        value=original(path)
        if path=='/workers/performance':
            value={'workers':[{'worker_id':f'llama-{lab["ports"][0]}','consecutive_failures':1}]}
        return value
    monkeypatch.setattr(lab['client'],'get',prior_failure)
    result=probe.run_experiment(**lab)
    assert result['passed'] is False
    assert 'prior consecutive' in result['error']
    assert lab['control'].stops==lab['control'].restores==0
    assert all(s['posts']==0 for s in lab['control'].states.values())


def test_stale_healthy_snapshot_cannot_prove_backend_recovery(lab,monkeypatch):
    original=lab['client'].get
    def stale(path):
        value=original(path)
        if path=='/workers/health' and lab['control'].restores:
            for worker in value['workers']:worker['last_checked_at']='2000-01-01T00:00:00+00:00'
        return value
    monkeypatch.setattr(lab['client'],'get',stale)
    lab['restore_timeout']=.25
    result=probe.run_experiment(**lab)
    assert result['functional_failover_passed'] is True, result
    assert result['passed'] is False and result['environment_restored'] is False


def test_windows_helper_uses_files_and_waits_for_process_not_pipe_eof(tmp_path, monkeypatch):
    observed = {}
    class Helper:
        returncode = 0
        def __init__(self, args, **kwargs):
            observed.update(kwargs)
            assert all(hasattr(kwargs[k], 'fileno') for k in ('stdin','stdout','stderr'))
            request = json.loads(kwargs['stdin'].read())
            assert request['operation'] == 'inspect'
            kwargs['stdout'].write(b'\xef\xbb\xbf{"gateway": null}')
            kwargs['stdout'].flush()
        def wait(self, timeout):
            observed['wait_timeout'] = timeout
            return 0
    monkeypatch.setattr(probe.subprocess,'Popen',Helper)
    result = probe.WindowsControl(tmp_path/'control').inspect((9931,9932),8002)
    assert result == {'gateway':None}
    assert observed['close_fds'] is True and observed['wait_timeout'] == 40


def test_windows_helper_timeout_kills_only_helper_with_bounded_wait(tmp_path, monkeypatch):
    calls = []
    class HungHelper:
        def __init__(self,*args,**kwargs):pass
        def wait(self,timeout):
            calls.append(('wait',timeout))
            raise subprocess.TimeoutExpired('powershell.exe',timeout)
        def kill(self):calls.append(('kill_helper',))
    monkeypatch.setattr(probe.subprocess,'Popen',HungHelper)
    with pytest.raises(RuntimeError,match='helper timed out'):
        probe.WindowsControl(tmp_path/'control').inspect((9931,9932),8002)
    assert calls == [('wait',40),('kill_helper',),('wait',5)]


def native_record(port):
    return dict(pid=1234,creation_utc='replacement',name='llama.exe',
        command_line=f'llama.exe serve -hf {probe.MODEL} --device Vulkan0 --gpu-layers 99 --threads 2 --ctx-size 2048 --predict 128 --host 127.0.0.1 --port {port} --metrics')


def test_native_restore_launches_directly_without_wait_or_admin_secret(tmp_path,monkeypatch):
    control=probe.WindowsControl(tmp_path/'control')
    monkeypatch.setattr(control,'inspect',lambda *a:{'backends':{'9931':None}})
    monkeypatch.setenv('ARCSPOT_ADMIN_TOKEN','not-for-native-process')
    monkeypatch.setattr(probe.subprocess,'DETACHED_PROCESS',8,raising=False)
    monkeypatch.setattr(probe.subprocess,'CREATE_NEW_PROCESS_GROUP',512,raising=False)
    captured={}
    class Native:
        pid=5678
        def __init__(self,args,**kwargs):
            captured.update(args=args,**kwargs)
            assert not kwargs['stdout'].closed and not kwargs['stderr'].closed
        def wait(self,*a,**kw):pytest.fail('Native service must not be waited on.')
    monkeypatch.setattr(probe.subprocess,'Popen',Native)
    result=control.restore(9931,{'llama_executable':'C:/WindowsApps/llama.exe'},tmp_path,tmp_path)
    assert result['launcher_pid']==5678 and result['launched'] is True
    assert captured['args'][:2]==['C:/WindowsApps/llama.exe','serve']
    assert captured['args'][captured['args'].index('--port')+1]=='9931'
    assert 'ARCSPOT_ADMIN_TOKEN' not in captured['env']
    assert captured['stdin']==subprocess.DEVNULL and captured['close_fds'] is True
    assert captured['creationflags']==520
    assert (tmp_path/'restored-9931.err.log').is_file()


@pytest.mark.parametrize('expected',[True,False])
def test_restore_reuses_expected_listener_and_refuses_unexpected_listener(tmp_path,monkeypatch,expected):
    control=probe.WindowsControl(tmp_path/'control')
    record=native_record(9931) if expected else dict(native_record(9931),name='other.exe')
    monkeypatch.setattr(control,'inspect',lambda *a:{'backends':{'9931':record}})
    monkeypatch.setattr(probe.subprocess,'Popen',lambda *a,**kw:pytest.fail('Existing listener must not be replaced.'))
    if expected:
        assert control.restore(9931,{},tmp_path,tmp_path)['launched'] is False
    else:
        with pytest.raises(RuntimeError,match='unexpected process'):
            control.restore(9931,{},tmp_path,tmp_path)


def saved_run(lab):
    result=probe.run_experiment(**lab)
    assert result['passed'] is True,result
    return {k:v for k,v in lab.items() if k in ('project','output','client','control','ports','gateway_port','restore_timeout')}


def test_finalizer_reuses_saved_request_and_preserves_original_evidence(lab,monkeypatch):
    arguments=saved_run(lab)
    (lab['output']/'result.json').unlink()  # Simulate interruption after native recovery.
    snapshots={p.name:p.read_bytes() for p in lab['output'].iterdir() if p.is_file()}
    posts=sum(s['posts'] for s in lab['control'].states.values())
    monkeypatch.setattr(lab['client'],'post_once',lambda *a:pytest.fail('Finalization must not POST.'))
    monkeypatch.setattr(lab['control'],'stop_task',lambda *a:pytest.fail('Finalization must not stop a native process.'))
    def reuse(*args):return {'launched':False}
    monkeypatch.setattr(lab['control'],'restore',reuse)
    result=probe.finalize_existing_run(**arguments)
    assert result['passed'] is True,result
    assert result['client_post_calls_during_finalization']==result['process_stops_during_finalization']==0
    assert sum(s['posts'] for s in lab['control'].states.values())==posts
    assert all((lab['output']/name).read_bytes()==raw for name,raw in snapshots.items())
    assert json.loads((lab['output']/'result.json').read_text())['finalized_from_saved_evidence'] is True


def test_finalizer_refuses_a_still_running_controller_before_restoration(lab,monkeypatch):
    arguments=saved_run(lab)
    old_result=(lab['output']/'result.json').read_bytes()
    inspect=lab['control'].inspect
    monkeypatch.setattr(lab['control'],'inspect',lambda *a:dict(inspect(*a),other_controllers=[{'ProcessId':999}]))
    monkeypatch.setattr(lab['control'],'restore',lambda *a:pytest.fail('Stop the other controller first.'))
    with pytest.raises(RuntimeError,match='still running'):
        probe.finalize_existing_run(**arguments)
    assert (lab['output']/'result.json').read_bytes()==old_result


def test_finalizer_rejects_extra_attempts_and_keeps_prior_result(lab):
    arguments=saved_run(lab)
    prior=(lab['output']/'result.json').read_bytes()
    path=lab['output']/'performance-after-request.json'
    value=json.loads(path.read_text())
    value['workers'][0]['total_attempts']+=1
    probe.save(path,value)
    result=probe.finalize_existing_run(**arguments)
    assert result['passed'] is False and result['functional_failover_passed'] is False
    backups=list(lab['output'].glob('result-before-finalization-*.json'))
    assert len(backups)==1 and backups[0].read_bytes()==prior


def test_saved_evidence_requires_matching_fault_task_and_diagnostic(lab):
    saved_run(lab)
    path=lab['output']/'fault.json'
    fault=json.loads(path.read_text());fault['task_id']+=1;probe.save(path,fault)
    result=probe.verify_saved_request(lab['output'],lab['ports'])
    assert result['functional_failover_passed'] is False
    path=lab['output']/'gateway-diagnostic.json'
    events=json.loads(path.read_text());events[0]['diagnostic_id']='wrong-id';probe.save(path,events)
    result=probe.verify_saved_request(lab['output'],lab['ports'])
    assert result['diagnostic_proof_passed'] is False
