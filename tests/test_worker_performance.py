import math

import pytest

from prometheus_client import REGISTRY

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
    [-1, float("nan"), float("inf"), True, "1.0", None],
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
