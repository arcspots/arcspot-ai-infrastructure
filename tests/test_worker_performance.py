import math

import pytest

from prometheus_client import REGISTRY

import app.worker_performance as performance_module
from app.worker_performance import WorkerPerformanceTracker


class FakeClock:
    def __init__(self):
        self.current = 100.0

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


def test_first_success_initializes_performance_snapshot():
    tracker = WorkerPerformanceTracker()

    snapshot = tracker.record_success(
        "performance-worker-a",
        "mock",
        2.0,
    )

    assert snapshot.total_attempts == 1
    assert snapshot.successful_executions == 1
    assert snapshot.failed_executions == 0
    assert snapshot.consecutive_failures == 0
    assert snapshot.last_success_latency_seconds == 2.0
    assert snapshot.ewma_latency_seconds == 2.0


def test_ewma_uses_exponential_weighting():
    tracker = WorkerPerformanceTracker(alpha=0.25)

    tracker.record_success("ewma-worker", "mock", 4.0)
    snapshot = tracker.record_success("ewma-worker", "mock", 8.0)

    assert snapshot.ewma_latency_seconds == pytest.approx(5.0)


def test_failures_do_not_pollute_success_latency_ewma():
    tracker = WorkerPerformanceTracker(alpha=0.5)

    tracker.record_success("failure-worker", "mock", 4.0)
    snapshot = tracker.record_failure("failure-worker", "mock", 0.1)

    assert snapshot.ewma_latency_seconds == 4.0
    assert snapshot.failed_executions == 1
    assert snapshot.consecutive_failures == 1
    assert snapshot.last_attempt_latency_seconds == 0.1


def test_success_resets_consecutive_failures():
    tracker = WorkerPerformanceTracker()

    tracker.record_failure("recovery-worker", "mock", 1.0)
    tracker.record_failure("recovery-worker", "mock", 1.5)

    snapshot = tracker.record_success("recovery-worker", "mock", 2.0)

    assert snapshot.failed_executions == 2
    assert snapshot.successful_executions == 1
    assert snapshot.consecutive_failures == 0


def test_snapshots_are_isolated_by_worker_and_provider():
    tracker = WorkerPerformanceTracker()

    tracker.record_success("isolated-worker", "mock", 1.0)
    tracker.record_success("isolated-worker", "llama_cpp", 3.0)

    mock = tracker.get_snapshot("isolated-worker", "mock")
    llama = tracker.get_snapshot("isolated-worker", "llama_cpp")

    assert mock.ewma_latency_seconds == 1.0
    assert llama.ewma_latency_seconds == 3.0
    assert len(tracker.list_snapshots()) == 2


def test_unknown_worker_has_no_snapshot():
    tracker = WorkerPerformanceTracker()

    assert tracker.get_snapshot("unknown-worker", "mock") is None


def test_success_records_monotonic_timestamp():
    clock = FakeClock()
    tracker = WorkerPerformanceTracker(clock=clock)

    clock.advance(5.0)
    snapshot = tracker.record_success("clock-worker", "mock", 1.0)

    assert snapshot.last_success_at == 105.0


@pytest.mark.parametrize("alpha", [0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises(ValueError):
        WorkerPerformanceTracker(alpha=alpha)


@pytest.mark.parametrize(
    "latency",
    [-1, float("nan"), float("inf"), True, "1.0"],
)
def test_invalid_latency_is_rejected(latency):
    tracker = WorkerPerformanceTracker()

    with pytest.raises(ValueError):
        tracker.record_success("invalid-worker", "mock", latency)


def test_empty_identity_is_rejected():
    tracker = WorkerPerformanceTracker()

    with pytest.raises(ValueError):
        tracker.record_success("", "mock", 1.0)

    with pytest.raises(ValueError):
        tracker.record_failure("worker", " ", 1.0)


def test_remove_worker_clears_metrics_and_internal_state():
    tracker = WorkerPerformanceTracker()
    worker = "performance-cleanup-worker"
    provider = "mock"

    tracker.record_success(worker, provider, 1.25)
    tracker.record_failure(worker, provider, 2.5)

    labels = {"worker": worker, "provider": provider}
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_executions_total",
        {**labels, "outcome": "success"},
    ) == 1.0

    assert tracker.remove_worker(worker, provider) is True
    assert tracker.remove_worker(worker, provider) is False

    assert tracker.get_snapshot(worker, provider) is None
    assert tracker.list_snapshots() == ()

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_executions_total",
        {**labels, "outcome": "success"},
    ) is None
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "failure"},
    ) is None
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_ewma_seconds", labels
    ) is None
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_consecutive_failures", labels
    ) is None



def test_remove_worker_preserves_state_when_metric_cleanup_fails(monkeypatch):
    tracker = WorkerPerformanceTracker()
    worker = "performance-cleanup-retry-worker"
    provider = "mock"

    tracker.record_success(worker, provider, 1.25)
    tracker.record_failure(worker, provider, 2.5)

    original_remove = performance_module.INFERENCE_LATENCY.remove
    calls = 0

    def fail_once(*labels):
        nonlocal calls
        calls += 1

        if calls == 1:
            raise RuntimeError("simulated failure during cleanup")

        return original_remove(*labels)

    monkeypatch.setattr(
        performance_module.INFERENCE_LATENCY,
        "remove",
        fail_once,
    )

    with pytest.raises(RuntimeError, match="simulated failure"):
        tracker.remove_worker(worker, provider)

    assert tracker.get_snapshot(worker, provider) is not None

    labels = {"worker": worker, "provider": provider}

    # Counters were removed before the histogram failure.
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_executions_total",
        {**labels, "outcome": "success"},
    ) is None
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_executions_total",
        {**labels, "outcome": "failure"},
    ) is None

    # Histograms must still be removed on the second attempt.
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "success"},
    ) == 1.0
    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "failure"},
    ) == 1.0

    assert tracker.remove_worker(worker, provider) is True
    assert tracker.remove_worker(worker, provider) is False

    assert tracker.get_snapshot(worker, provider) is None

def test_remove_worker_recovers_when_second_histogram_removal_fails(
    monkeypatch,
):
    tracker = WorkerPerformanceTracker()
    worker = "performance-second-histogram-worker"
    provider = "mock"

    tracker.record_success(worker, provider, 1.25)
    tracker.record_failure(worker, provider, 2.5)

    original_remove = performance_module.INFERENCE_LATENCY.remove
    calls = 0

    def fail_second_removal(*labels):
        nonlocal calls
        calls += 1

        if calls == 2:
            raise RuntimeError("failure while removing the failure histogram")

        return original_remove(*labels)

    monkeypatch.setattr(
        performance_module.INFERENCE_LATENCY,
        "remove",
        fail_second_removal,
    )

    with pytest.raises(RuntimeError, match="failure while removing"):
        tracker.remove_worker(worker, provider)

    labels = {"worker": worker, "provider": provider}

    assert tracker.get_snapshot(worker, provider) is not None

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "success"},
    ) is None

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "failure"},
    ) == 1.0

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_ewma_seconds",
        labels,
    ) is not None

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_consecutive_failures",
        labels,
    ) == 1.0

    assert tracker.remove_worker(worker, provider) is True
    assert tracker.get_snapshot(worker, provider) is None

    for metric_name in (
        "arcspot_worker_inference_latency_ewma_seconds",
        "arcspot_worker_inference_consecutive_failures",
    ):
        assert REGISTRY.get_sample_value(metric_name, labels) is None

    assert REGISTRY.get_sample_value(
        "arcspot_worker_inference_latency_seconds_count",
        {**labels, "outcome": "failure"},
    ) is None


def test_success_without_latency_preserves_existing_ewma():
    tracker = WorkerPerformanceTracker(alpha=0.5)

    tracker.record_success("stream-worker", "mock", 2.0)
    snapshot = tracker.record_success("stream-worker", "mock", None)

    assert snapshot.total_attempts == 2
    assert snapshot.successful_executions == 2
    assert snapshot.last_attempt_latency_seconds is None
    assert snapshot.last_success_latency_seconds == 2.0
    assert snapshot.ewma_latency_seconds == 2.0


def test_success_without_latency_does_not_initialize_ewma():
    tracker = WorkerPerformanceTracker()

    snapshot = tracker.record_success("stream-cold-worker", "mock", None)

    assert snapshot.successful_executions == 1
    assert snapshot.last_attempt_latency_seconds is None
    assert snapshot.last_success_latency_seconds is None
    assert snapshot.ewma_latency_seconds is None


def test_failure_without_latency_updates_failures_without_histogram_sample():
    tracker = WorkerPerformanceTracker()
    worker = "stream-failure-worker"
    provider = "mock"

    snapshot = tracker.record_failure(worker, provider, None)

    assert snapshot.total_attempts == 1
    assert snapshot.failed_executions == 1
    assert snapshot.consecutive_failures == 1
    assert snapshot.last_attempt_latency_seconds is None
    assert snapshot.ewma_latency_seconds is None

def test_non_callable_clock_is_rejected():
    with pytest.raises(ValueError, match="clock precisa ser"):
        WorkerPerformanceTracker(clock=123)


def test_recent_counters_forget_attempts_older_than_the_window():
    clock = FakeClock()
    tracker = WorkerPerformanceTracker(failure_window_seconds=60, clock=clock)

    tracker.record_failure("window-worker", "mock", 0.1)
    clock.advance(30.0)
    snapshot = tracker.record_success("window-worker", "mock", 0.1)

    assert (snapshot.recent_attempts, snapshot.recent_failures) == (2, 1)
    assert snapshot.recent_failure_rate == 0.5

    clock.advance(30.0)
    snapshot = tracker.record_success("window-worker", "mock", 0.1)

    assert (snapshot.recent_attempts, snapshot.recent_failures) == (2, 0)
    assert snapshot.recent_failure_rate == 0.0

    # Lifetime counters keep their meaning.
    assert snapshot.total_attempts == 3
    assert snapshot.failed_executions == 1


def test_recent_failures_expire_on_read_without_new_traffic():
    clock = FakeClock()
    tracker = WorkerPerformanceTracker(failure_window_seconds=60, clock=clock)

    tracker.record_failure("idle-worker", "mock", 0.1)
    clock.advance(59.0)
    assert tracker.get_snapshot("idle-worker", "mock").recent_failure_rate == 1.0

    clock.advance(1.0)
    snapshot = tracker.get_snapshot("idle-worker", "mock")
    assert snapshot.recent_attempts == 0
    assert snapshot.recent_failure_rate == 0.0
    assert tracker.list_snapshots() == (snapshot,)


@pytest.mark.parametrize(
    "window", [0, -1, float("nan"), float("inf"), True, "60"]
)
def test_invalid_failure_window_is_rejected(window):
    with pytest.raises(ValueError, match="failure_window_seconds"):
        WorkerPerformanceTracker(failure_window_seconds=window)
