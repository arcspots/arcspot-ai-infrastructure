"""Safety and SSE contract checks before real Windows fault injection."""
import json

from scripts import profile_stream_interruption as probe


def test_active_task_accepts_idle_slot_without_task_id():
    baseline = {'id': 0, 'is_processing': False}
    active = {'id': 0, 'is_processing': True, 'id_task': 456}
    assert probe.new_active_task(baseline, active)
    assert not probe.new_active_task(baseline, dict(active, id_task=None))
    assert not probe.new_active_task(dict(baseline, id_task=456), active)


def frame(value):
    return dict(received_at_utc='2026-12-07T00:00:00+00:00', data=json.dumps(value))


def test_partial_content_then_error_and_done_is_expected_contract():
    request_id = 'stream-fault-test'
    trace = dict(http_status=200, client_post_calls=1,
        response_request_id=request_id, diagnostic_id='unique-diagnostic', events=[
            frame({'id':'chatcmpl-'+request_id, 'choices':[{'delta':{'content':'partial'},'finish_reason':None}]}),
            frame({'error':{'type':'inference_provider_error','message':'Inference provider failed.'}}),
            dict(received_at_utc='2026-12-07T00:00:01+00:00',data='[DONE]')])
    assert probe.assess_wire(trace, request_id)
    trace['events'][1:1] = [frame({'choices':[{'delta':{},'finish_reason':'stop'}]})]
    assert not probe.assess_wire(trace, request_id)


def test_completed_stream_or_client_disconnect_cannot_count_as_interruption():
    request_id = 'stream-fault-test'
    trace = dict(http_status=200, client_post_calls=1,
        response_request_id=request_id, diagnostic_id='unique-diagnostic', events=[
            frame({'id':'chatcmpl-'+request_id,'choices':[{'delta':{'content':'partial'},'finish_reason':None}]}),
            frame({'choices':[{'delta':{},'finish_reason':'length'}]}),
            dict(data='[DONE]')])
    assert not probe.assess_wire(trace, request_id)
    trace['events'][1] = frame({'error':{'type':'inference_provider_error'}})
    trace['client_error'] = 'IncompleteRead: connection closed'
    assert not probe.assess_wire(trace, request_id)


def test_idle_or_missing_native_task_refuses_fault_before_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(probe,'PORTS',(9931,9932))
    class Control:
        def __init__(self): self.stops=0
        def inspect(self,ports,gateway_port):
            return dict(gateway={'pid':1},available_ram_mib=2048,other_controllers=[],
                backends={'9931':{'name':'llama.exe'},'9932':{'name':'llama.exe'}})
        def stop_task(self,*args):
            self.stops+=1
            raise AssertionError('No native task was eligible for termination.')
    class Client:
        def slots(self,port):return [dict(id=0,id_task=1,is_processing=False)]
    control=Control()
    monkeypatch.setattr(probe,'valid_native',lambda *args:True)
    monkeypatch.setattr(probe,'public_snapshot',lambda *args:{'workers':[]})
    monkeypatch.setattr(probe,'healthy_idle',lambda *args:False)
    client=Client()
    client.metrics=lambda: 'unused'
    result=probe.run(tmp_path,tmp_path/'run',control=control,client=client)
    assert not result['passed'] and control.stops==0
    assert 'full available capacity' in result['error']
