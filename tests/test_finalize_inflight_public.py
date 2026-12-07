"""Public-only finalization against the real gateway and saved retry evidence."""
import json

import pytest

from scripts import finalize_inflight_public as public
from test_profile_inflight_failover import lab, probe, saved_run


def public_arguments(lab, monkeypatch):
    args = saved_run(lab)
    lab['client'].token = ''
    get = lab['client'].get
    def public_get(path):
        assert not path.startswith('/workers/'), 'Private endpoint called'
        return get(path)
    monkeypatch.setattr(lab['client'], 'get', public_get)
    def forbidden(*a, **kw):
        pytest.fail('Public finalization must not POST, stop or restore a native backend.')
    monkeypatch.setattr(lab['client'], 'post_once', forbidden)
    monkeypatch.setattr(lab['control'], 'stop_task', forbidden)
    monkeypatch.setattr(lab['control'], 'restore', forbidden)
    args.pop('restore_timeout')
    args.update(controller=probe, timeout=2, poll_interval=.01)
    return args


def test_public_finalizer_works_without_token_and_preserves_saved_request(lab, monkeypatch):
    args = public_arguments(lab, monkeypatch)
    original = {p.name: p.read_bytes() for p in lab['output'].iterdir() if p.is_file()}
    posts = sum(s['posts'] for s in lab['control'].states.values())
    result = public.finalize(**args)
    assert result['passed'] is True, result
    assert result['finalization_method'] == 'public-get-endpoints'
    assert result['client_post_calls_during_finalization'] == result['process_stops_during_finalization'] == 0
    assert result['native_launches_during_finalization'] == 0
    assert all(w['successful_health_checks'] >= 2 and w['failed_health_checks'] == 0
               for w in result['health_check_deltas'])
    assert sum(s['posts'] for s in lab['control'].states.values()) == posts
    assert all((lab['output']/name).read_bytes() == raw for name, raw in original.items() if name != 'result.json')
    backups = list(lab['output'].glob('result-before-public-finalization-*.json'))
    assert len(backups) == 1 and backups[0].read_bytes() == original['result.json']


def test_frozen_healthy_metrics_do_not_prove_fresh_worker_checks(lab, monkeypatch):
    args = public_arguments(lab, monkeypatch)
    text = lab['client'].metrics()
    monkeypatch.setattr(lab['client'], 'metrics', lambda: text)
    args['timeout'] = .06
    result = public.finalize(**args)
    assert result['passed'] is False and result['environment_restored'] is False
    assert 'not all verified' in result['restore_error']


def test_missing_public_gauges_cannot_be_treated_as_idle_zero(lab, monkeypatch):
    args = public_arguments(lab, monkeypatch)
    monkeypatch.setattr(lab['client'], 'metrics', lambda: '')
    result = public.finalize(**args)
    assert result['passed'] is False
    assert 'Missing, duplicate or non-finite metric' in result['restore_error']


def test_public_finalizer_refuses_survivor_identity_change(lab, monkeypatch):
    args = public_arguments(lab, monkeypatch)
    old = json.loads((lab['output']/'fault-candidate.json').read_text())
    survivor = next(p for p in lab['ports'] if p != old['port'])
    lab['control'].pids[survivor] += 10
    result = public.finalize(**args)
    assert result['passed'] is False and result['survivor_identity_unchanged'] is False


def test_bad_saved_attempt_proof_does_not_pass_with_healthy_public_pool(lab, monkeypatch):
    args = public_arguments(lab, monkeypatch)
    path = lab['output']/'performance-after-request.json'
    value = json.loads(path.read_text())
    value['workers'][0]['total_attempts'] += 1
    probe.save(path, value)
    result = public.finalize(**args)
    assert result['environment_restored'] is True
    assert result['functional_failover_passed'] is False and result['passed'] is False


@pytest.mark.parametrize('text', ['', 'test_metric 0\ntest_metric 0', 'test_metric NaN', 'test_metric +Inf'])
def test_required_metric_requires_one_finite_series(text):
    with pytest.raises(ValueError):
        public.metric(text, 'test_metric', {})


def test_one_new_success_cannot_prove_a_check_started_after_baseline():
    before = dict(workers=[dict(worker_id='llama-9931',successful_health_checks=10.,failed_health_checks=1.)])
    after = dict(workers=[dict(worker_id='llama-9931',successful_health_checks=11.,failed_health_checks=1.)])
    assert public.fresh_checks(before, after)[1] is False
    after['workers'][0]['successful_health_checks'] = 12.
    assert public.fresh_checks(before, after)[1] is True
    after['workers'][0]['failed_health_checks'] = 2.
    assert public.fresh_checks(before, after)[1] is False
