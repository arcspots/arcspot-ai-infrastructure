"""Saved stream evidence can be audited after a controller reporting failure."""
import json

from scripts import finalize_stream_interruption as finalizer
from scripts import profile_inflight_failover as base


def metrics(*, completed):
    rows = []
    for port in (9931, 9932):
        labels = f'{{worker="llama-{port}",provider="llama_cpp"}}'
        values = dict(health_status=1, health_consecutive_failures=0, active_requests=0,
            max_concurrency=2, available_capacity=2, token_capacity=2048,
            reserved_tokens=0, available_tokens=2048)
        rows.extend(f'arcspot_worker_{name}{labels} {value}' for name, value in values.items())
        rows.append(f'arcspot_worker_health_checks_total{{worker="llama-{port}",provider="llama_cpp",result="success"}} 5')
        for outcome in ('success','failure','cancelled'):
            value = int(completed and port == 9931 and outcome == 'failure')
            rows.append(f'arcspot_worker_inference_attempts_total{{provider="llama_cpp",worker_id="llama-{port}",outcome="{outcome}"}} {value}')
    rows.extend(('arcspot_inference_active_requests 0','arcspot_inference_waiting_requests 0'))
    for outcome in ('success','failure','cancelled'):
        rows.append(f'arcspot_inference_outcomes_total{{provider="llama_cpp",outcome="{outcome}"}} {int(completed and outcome == "failure")}')
    rows.append('arcspot_http_requests_total{provider="llama_cpp",streaming="true",status="stream_error"} '
                + str(int(completed)))
    return '\n'.join(rows)+'\n'


def write_evidence(folder):
    request_id = 'stream-fault-fixture'
    base.save(folder/'request.json',dict(request_id=request_id,stream=True))
    base.save(folder/'native-slots-before.json',{'9931':[{'id':0,'is_processing':False}],
                                                  '9932':[{'id':0,'is_processing':False}]})
    active = {'id':0,'id_task':400,'is_processing':True}
    base.save(folder/'fault-candidate.json',{'port':9931,'slot':active})
    base.save(folder/'fault.json',dict(port=9931,slot_id=0,task_id=400,stopped=True,
        processing_rechecked=True,stop_requested_at_utc='2026-12-07T00:00:02+00:00'))
    content = {'id':'chatcmpl-'+request_id,'choices':[{'delta':{'content':'one'},'finish_reason':None}]}
    error = {'error':{'type':'inference_provider_error','message':'Inference provider failed.'}}
    base.save(folder/'client-stream.json',dict(http_status=200,client_post_calls=1,
        response_request_id=request_id,diagnostic_id='diagnostic-123',events=[
            {'data':json.dumps(content),'received_at_utc':'2026-12-07T00:00:01+00:00'},
            {'data':json.dumps(error),'received_at_utc':'2026-12-07T00:00:03+00:00'},
            {'data':'[DONE]','received_at_utc':'2026-12-07T00:00:03+00:00'}]))
    (folder/'metrics-before.prom').write_text(metrics(completed=False))
    (folder/'metrics-after-request.prom').write_text(metrics(completed=True))


def test_audit_recovers_request_proof_from_saved_files(tmp_path):
    write_evidence(tmp_path)
    proof = finalizer.audit_saved_request(tmp_path)
    assert proof['request_contract_passed'] is True, proof
    assert proof['content_before_fault'] is True
    assert proof['worker_attempt_deltas']['9931']['failure'] == 1
    assert proof['worker_attempt_deltas']['9932']['failure'] == 0


def test_saved_proof_refuses_content_after_fault(tmp_path):
    write_evidence(tmp_path)
    path=tmp_path/'client-stream.json'
    trace=json.loads(path.read_text())
    trace['events'][0]['received_at_utc']='2026-12-07T00:00:04+00:00'
    base.save(path,trace)
    assert finalizer.audit_saved_request(tmp_path)['request_contract_passed'] is False
