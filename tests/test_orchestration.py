import asyncio
import math

from prometheus_client import REGISTRY

import pytest

import app.orchestration as orchestration_module
import app.worker_performance as performance_module
from app.worker_performance import WorkerPerformanceTracker

from app.orchestration import (
    InferenceOrchestrator,
    NoAvailableWorker,
    WorkerRecord,
    WorkerRegistry,
)


class FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name


def create_orchestrator():
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)
    return registry, orchestrator



def test_registry_unregister_preserves_worker_when_metric_cleanup_fails(
    monkeypatch,
):
    registry = WorkerRegistry()
    worker_id = "registry-cleanup-retry-worker"
    worker = WorkerRecord(worker_id, FakeProvider("mock"))

    registry.register(worker)

    original_remove = orchestration_module.WORKER_UTILIZATION.remove
    calls = 0

    def fail_once(*labels):
        nonlocal calls
        calls += 1

        if calls == 1:
            raise RuntimeError("simulated failure in the capacity metric")

        return original_remove(*labels)

    monkeypatch.setattr(
        orchestration_module.WORKER_UTILIZATION,
        "remove",
        fail_once,
    )

    with pytest.raises(RuntimeError, match="simulated failure"):
        registry.unregister(worker_id)

    assert registry.get(worker_id) is worker

    removed = registry.unregister(worker_id)

    assert removed is worker
    assert registry.list_workers() == ()

def test_registry_register_rolls_back_partial_capacity_metrics(monkeypatch):
    registry = WorkerRegistry()
    worker_id = "registry-partial-metrics-worker"
    worker = WorkerRecord(worker_id, FakeProvider("mock"))

    def fail_labels(*labels):
        raise RuntimeError("simulated utilization metric failure")

    monkeypatch.setattr(
        orchestration_module.WORKER_UTILIZATION,
        "labels",
        fail_labels,
    )

    with pytest.raises(
        RuntimeError,
        match="simulated utilization metric failure",
    ):
        registry.register(worker)

    assert registry.list_workers() == ()

    metric_names = (
        "arcspot_worker_active_requests",
        "arcspot_worker_max_concurrency",
        "arcspot_worker_utilization_ratio",
        "arcspot_worker_available_capacity",
    )
    labels = {"worker": worker_id, "provider": "mock"}

    for metric_name in metric_names:
        assert REGISTRY.get_sample_value(metric_name, labels) is None


def test_registry_register_preserves_update_error_when_rollback_fails(
    monkeypatch,
):
    registry = WorkerRegistry()
    worker_id = "registry-rollback-failure-worker"
    worker = WorkerRecord(worker_id, FakeProvider("mock"))

    original_remove = orchestration_module.WORKER_ACTIVE_REQUESTS.remove
    remove_calls = []

    def fail_active_removal(*labels):
        remove_calls.append(labels)
        raise RuntimeError("simulated rollback failure")

    def fail_utilization(*labels):
        raise ValueError("simulated original update failure")

    monkeypatch.setattr(
        orchestration_module.WORKER_ACTIVE_REQUESTS,
        "remove",
        fail_active_removal,
    )
    monkeypatch.setattr(
        orchestration_module.WORKER_UTILIZATION,
        "labels",
        fail_utilization,
    )

    with pytest.raises(
        ValueError,
        match="simulated original update failure",
    ) as captured:
        registry.register(worker)

    assert isinstance(captured.value.__cause__, RuntimeError)
    assert str(captured.value.__cause__) == "simulated rollback failure"
    assert len(remove_calls) == 1
    assert registry.list_workers() == ()

    labels = {"worker": worker_id, "provider": "mock"}
    assert REGISTRY.get_sample_value(
        "arcspot_worker_max_concurrency",
        labels,
    ) is None
    assert REGISTRY.get_sample_value(
        "arcspot_worker_available_capacity",
        labels,
    ) is None


def test_registry_register_failure_does_not_leave_worker_registered(
    monkeypatch,
):
    registry = WorkerRegistry()
    worker = WorkerRecord(
        "registry-register-failure-worker",
        FakeProvider("mock"),
    )

    def fail_metrics(_worker):
        raise RuntimeError("simulated metrics failure")

    monkeypatch.setattr(
        orchestration_module,
        "_update_worker_capacity_metrics",
        fail_metrics,
    )

    with pytest.raises(RuntimeError, match="simulated metrics failure"):
        registry.register(worker)

    assert registry.list_workers() == ()


def test_registry_registers_and_lists_workers():
    registry, _ = create_orchestrator()

    registry.register(
        WorkerRecord("worker-b", FakeProvider("mock"))
    )
    registry.register(
        WorkerRecord("worker-a", FakeProvider("llama_cpp"))
    )

    assert [
        worker.worker_id for worker in registry.list_workers()
    ] == ["worker-a", "worker-b"]


def test_registry_rejects_duplicate_worker_ids():
    registry, _ = create_orchestrator()

    registry.register(
        WorkerRecord("worker-a", FakeProvider("mock"))
    )

    with pytest.raises(ValueError, match="já está registrado"):
        registry.register(
            WorkerRecord("worker-a", FakeProvider("mock"))
        )


def test_registry_validates_capacity():
    with pytest.raises(ValueError, match="max_concurrency"):
        WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            max_concurrency=0,
        )


@pytest.mark.parametrize(
    "value",
    [True, 1.5, math.nan, math.inf, "2"],
)
def test_worker_record_rejects_invalid_max_concurrency(value):
    with pytest.raises(ValueError, match="max_concurrency"):
        WorkerRecord(
            "worker-invalid-capacity",
            FakeProvider("mock"),
            max_concurrency=value,
        )


@pytest.mark.parametrize(
    "value",
    [True, 1.5, math.nan, math.inf, "1"],
)
def test_worker_record_rejects_invalid_active_requests(value):
    with pytest.raises(ValueError, match="active_requests"):
        WorkerRecord(
            "worker-invalid-active-requests",
            FakeProvider("mock"),
            max_concurrency=2,
            active_requests=value,
        )


def test_orchestrator_selects_least_loaded_worker():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                max_concurrency=2,
                health_status="HEALTHY",
            )
        )
        registry.register(
            WorkerRecord(
                "worker-b",
                FakeProvider("mock"),
                max_concurrency=2,
                health_status="HEALTHY",
            )
        )

        first = await orchestrator.acquire()
        second = await orchestrator.acquire()

        assert first.worker.worker_id == "worker-a"
        assert second.worker.worker_id == "worker-b"

        await first.release()
        await second.release()

    asyncio.run(scenario())


def test_healthy_worker_has_priority_over_degraded_worker():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                health_status="DEGRADED",
            )
        )
        registry.register(
            WorkerRecord(
                "worker-b",
                FakeProvider("mock"),
                health_status="HEALTHY",
            )
        )

        lease = await orchestrator.acquire()

        assert lease.worker.worker_id == "worker-b"

        await lease.release()

    asyncio.run(scenario())


def test_unknown_and_unhealthy_workers_are_not_selected():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                health_status="UNKNOWN",
            )
        )
        registry.register(
            WorkerRecord(
                "worker-b",
                FakeProvider("mock"),
                health_status="UNHEALTHY",
            )
        )

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire()

    asyncio.run(scenario())


def test_acquire_survives_routing_metrics_failures(monkeypatch):
    async def scenario():
        registry, orchestrator = create_orchestrator()

        worker = WorkerRecord(
            "acquire-metrics-failure-worker",
            FakeProvider("mock"),
            max_concurrency=1,
            health_status="HEALTHY",
        )
        registry.register(worker)

        original_update = orchestration_module._update_worker_capacity_metrics

        def fail_capacity_metrics(_worker):
            raise RuntimeError("simulated acquisition metrics failure")

        monkeypatch.setattr(
            orchestration_module,
            "_update_worker_capacity_metrics",
            fail_capacity_metrics,
        )

        lease = await orchestrator.acquire()
        assert lease.worker is worker
        assert worker.active_requests == 1

        monkeypatch.setattr(
            orchestration_module,
            "_update_worker_capacity_metrics",
            original_update,
        )
        await lease.release()
        assert worker.active_requests == 0

        original_decision_labels = orchestration_module.ROUTING_DECISIONS.labels

        class FailingDecisionMetric:
            def inc(self):
                raise RuntimeError("simulated routing decision metric failure")

        monkeypatch.setattr(
            orchestration_module.ROUTING_DECISIONS,
            "labels",
            lambda *labels: FailingDecisionMetric(),
        )

        lease = await orchestrator.acquire()
        assert lease.worker is worker
        assert worker.active_requests == 1

        monkeypatch.setattr(
            orchestration_module.ROUTING_DECISIONS,
            "labels",
            original_decision_labels,
        )
        await lease.release()
        assert worker.active_requests == 0

        original_observe = orchestration_module.ROUTING_DURATION.observe

        def fail_duration_observation(_value):
            raise RuntimeError("simulated routing duration metric failure")

        monkeypatch.setattr(
            orchestration_module.ROUTING_DURATION,
            "observe",
            fail_duration_observation,
        )

        lease = await orchestrator.acquire()
        assert lease.worker is worker
        assert worker.active_requests == 1

        monkeypatch.setattr(
            orchestration_module.ROUTING_DURATION,
            "observe",
            original_observe,
        )
        await lease.release()
        assert worker.active_requests == 0

    asyncio.run(scenario())



def test_release_survives_capacity_metrics_failure(monkeypatch):
    async def scenario():
        registry, orchestrator = create_orchestrator()

        worker = WorkerRecord(
            "release-metrics-failure-worker",
            FakeProvider("mock"),
            max_concurrency=1,
            health_status="HEALTHY",
        )
        registry.register(worker)

        lease = await orchestrator.acquire()
        assert worker.active_requests == 1

        original_update = orchestration_module._update_worker_capacity_metrics

        def fail_capacity_metrics(_worker):
            raise RuntimeError("simulated release metrics failure")

        monkeypatch.setattr(
            orchestration_module,
            "_update_worker_capacity_metrics",
            fail_capacity_metrics,
        )

        await lease.release()
        assert worker.active_requests == 0

        # The second call remains idempotent.
        await lease.release()
        assert worker.active_requests == 0

        # After restoring metrics, the worker must accept another request.
        monkeypatch.setattr(
            orchestration_module,
            "_update_worker_capacity_metrics",
            original_update,
        )

        next_lease = await orchestrator.acquire()
        assert next_lease.worker is worker
        assert worker.active_requests == 1

        await next_lease.release()
        assert worker.active_requests == 0

    asyncio.run(scenario())

def test_worker_capacity_is_enforced():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                max_concurrency=1,
                health_status="HEALTHY",
            )
        )

        lease = await orchestrator.acquire()

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire()

        await lease.release()

        next_lease = await orchestrator.acquire()
        assert next_lease.worker.worker_id == "worker-a"

        await next_lease.release()

    asyncio.run(scenario())


def test_lease_release_is_idempotent():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        worker = WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )
        registry.register(worker)

        lease = await orchestrator.acquire()

        await lease.release()
        await lease.release()

        assert worker.active_requests == 0

    asyncio.run(scenario())


def test_excluded_worker_supports_future_fallback():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        for worker_id in ("worker-a", "worker-b"):
            registry.register(
                WorkerRecord(
                    worker_id,
                    FakeProvider("mock"),
                    health_status="HEALTHY",
                )
            )

        lease = await orchestrator.acquire(
            exclude_worker_ids={"worker-a"}
        )

        assert lease.worker.worker_id == "worker-b"

        await lease.release()

    asyncio.run(scenario())



def test_orchestrator_unregister_recovers_after_tracker_cleanup_failure(
    monkeypatch,
):
    async def scenario():
        registry = WorkerRegistry()
        tracker = WorkerPerformanceTracker()
        orchestrator = InferenceOrchestrator(registry, tracker)

        worker_id = "orchestrator-cleanup-retry-worker"
        provider = "mock"

        worker = WorkerRecord(
            worker_id,
            FakeProvider(provider),
        )
        registry.register(worker)
        tracker.record_success(worker_id, provider, 1.0)

        original_remove = tracker.remove_worker
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1

            if calls == 1:
                raise RuntimeError("simulated failure in the tracker")

            return original_remove(*args, **kwargs)

        monkeypatch.setattr(tracker, "remove_worker", fail_once)

        with pytest.raises(RuntimeError, match="simulated failure"):
            await orchestrator.unregister_worker(worker_id)

        assert registry.get(worker_id) is worker
        assert tracker.get_snapshot(worker_id, provider) is not None

        removed = await orchestrator.unregister_worker(worker_id)

        assert removed is worker
        assert registry.list_workers() == ()
        assert tracker.get_snapshot(worker_id, provider) is None

    asyncio.run(scenario())

def test_orchestrator_unregister_recovers_after_partial_tracker_cleanup(
    monkeypatch,
):
    async def scenario():
        registry = WorkerRegistry()
        tracker = WorkerPerformanceTracker()
        orchestrator = InferenceOrchestrator(registry, tracker)

        worker_id = "orchestrator-partial-cleanup-worker"
        provider = "mock"
        labels = {"worker": worker_id, "provider": provider}

        worker = WorkerRecord(worker_id, FakeProvider(provider))
        registry.register(worker)

        tracker.record_success(worker_id, provider, 1.25)
        tracker.record_failure(worker_id, provider, 2.5)

        original_remove = performance_module.INFERENCE_LATENCY.remove
        calls = 0

        def fail_second_removal(*metric_labels):
            nonlocal calls
            calls += 1

            if calls == 2:
                raise RuntimeError("failure during the second histogram removal")

            return original_remove(*metric_labels)

        monkeypatch.setattr(
            performance_module.INFERENCE_LATENCY,
            "remove",
            fail_second_removal,
        )

        with pytest.raises(RuntimeError, match="second histogram removal"):
            await orchestrator.unregister_worker(worker_id)

        assert registry.get(worker_id) is worker
        assert tracker.get_snapshot(worker_id, provider) is not None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "success"},
        ) is None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "failure"},
        ) == 1.0

        assert REGISTRY.get_sample_value(
            "arcspot_worker_utilization_ratio",
            labels,
        ) is not None

        removed = await orchestrator.unregister_worker(worker_id)

        assert removed is worker
        assert registry.list_workers() == ()
        assert tracker.get_snapshot(worker_id, provider) is None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_inference_latency_seconds_count",
            {**labels, "outcome": "failure"},
        ) is None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_utilization_ratio",
            labels,
        ) is None

    asyncio.run(scenario())


def test_worker_cannot_be_removed_while_active():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                health_status="HEALTHY",
            )
        )

        lease = await orchestrator.acquire()

        with pytest.raises(RuntimeError, match="requisições ativas"):
            await orchestrator.unregister_worker("worker-a")

        await lease.release()

        removed = await orchestrator.unregister_worker("worker-a")
        assert removed.worker_id == "worker-a"

    asyncio.run(scenario())


def test_snapshot_reports_worker_capacity():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                max_concurrency=4,
                health_status="HEALTHY",
            )
        )

        lease = await orchestrator.acquire()
        snapshot = await orchestrator.snapshot()

        assert snapshot[0]["active_requests"] == 1
        assert snapshot[0]["max_concurrency"] == 4
        assert snapshot[0]["utilization"] == 0.25

        await lease.release()

    asyncio.run(scenario())


def test_worker_lease_release_survives_caller_cancellation():
    async def run_test():
        registry, orchestrator = create_orchestrator()

        worker = WorkerRecord(
            "worker-cancellation-test",
            FakeProvider("mock"),
            max_concurrency=1,
            health_status="HEALTHY",
        )
        registry.register(worker)

        lease = await orchestrator.acquire()

        await orchestrator._lock.acquire()
        task = asyncio.create_task(lease.release())
        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        orchestrator._lock.release()
        await asyncio.shield(lease._release_task)

        assert worker.active_requests == 0

        await lease.release()
        assert worker.active_requests == 0

    asyncio.run(run_test())


def _build_performance_orchestrator(workers):
    registry = WorkerRegistry()
    tracker = WorkerPerformanceTracker(alpha=1.0)

    for worker in workers:
        registry.register(worker)

    orchestrator = InferenceOrchestrator(
        registry,
        performance_tracker=tracker,
        min_successful_executions=3,
    )

    return registry, tracker, orchestrator


def _record_successes(tracker, worker_id, provider, latency, count=3):
    for _ in range(count):
        tracker.record_success(worker_id, provider, latency)


def test_router_uses_cold_start_fallback_with_incomplete_history():
    async def scenario():
        worker_a = WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
            active_requests=1,
        )
        worker_b = WorkerRecord(
            "worker-b",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [worker_a, worker_b]
        )

        # One success must not enable latency-based routing.
        tracker.record_success("worker-a", "mock", 0.001)

        lease = await orchestrator.acquire()

        assert lease.worker.worker_id == "worker-b"

        await lease.release()

    asyncio.run(scenario())


def test_router_prefers_lower_latency_after_minimum_history():
    async def scenario():
        worker_a = WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )
        worker_b = WorkerRecord(
            "worker-b",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [worker_a, worker_b]
        )

        _record_successes(tracker, "worker-a", "mock", 0.20)
        _record_successes(tracker, "worker-b", "mock", 0.10)

        lease = await orchestrator.acquire()

        assert lease.worker.worker_id == "worker-b"

        await lease.release()

    asyncio.run(scenario())


def test_router_keeps_health_priority_over_latency():
    async def scenario():
        healthy = WorkerRecord(
            "worker-healthy",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )
        degraded = WorkerRecord(
            "worker-degraded",
            FakeProvider("mock"),
            health_status="DEGRADED",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [degraded, healthy]
        )

        _record_successes(
            tracker, "worker-healthy", "mock", 0.90
        )
        _record_successes(
            tracker, "worker-degraded", "mock", 0.01
        )

        lease = await orchestrator.acquire()

        assert lease.worker.worker_id == "worker-healthy"

        await lease.release()

    asyncio.run(scenario())


def test_router_penalizes_high_utilization():
    async def scenario():
        fast_but_loaded = WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
            active_requests=2,
        )
        slower_but_idle = WorkerRecord(
            "worker-b",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [fast_but_loaded, slower_but_idle]
        )

        _record_successes(
            tracker, "worker-a", "mock", 0.10
        )
        _record_successes(
            tracker, "worker-b", "mock", 0.12
        )

        # A: 0.10 * (1 + 2/4) = 0.15
        # B: 0.12 * (1 + 0/4) = 0.12
        lease = await orchestrator.acquire()

        assert lease.worker.worker_id == "worker-b"

        await lease.release()

    asyncio.run(scenario())


def test_router_rejects_invalid_minimum_sample_count():
    registry = WorkerRegistry()

    for invalid_value in (0, -1, True, 1.5):
        with pytest.raises(
            ValueError,
            match="min_successful_executions",
        ):
            InferenceOrchestrator(
                registry,
                min_successful_executions=invalid_value,
            )


def test_worker_capacity_metrics_follow_lifecycle():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        worker_id = "metrics-capacity-test-worker"
        provider_name = "metrics-test"
        labels = {"worker": worker_id, "provider": provider_name}

        worker = WorkerRecord(
            worker_id,
            FakeProvider(provider_name),
            max_concurrency=4,
            health_status="HEALTHY",
        )
        registry.register(worker)

        assert REGISTRY.get_sample_value(
            "arcspot_worker_max_concurrency", labels
        ) == 4
        assert REGISTRY.get_sample_value(
            "arcspot_worker_utilization_ratio", labels
        ) == 0
        assert REGISTRY.get_sample_value(
            "arcspot_worker_available_capacity", labels
        ) == 4
        assert REGISTRY.get_sample_value(
            "arcspot_worker_active_requests", labels
        ) == 0

        lease = await orchestrator.acquire()

        assert REGISTRY.get_sample_value(
            "arcspot_worker_active_requests", labels
        ) == 1
        assert REGISTRY.get_sample_value(
            "arcspot_worker_utilization_ratio", labels
        ) == 0.25
        assert REGISTRY.get_sample_value(
            "arcspot_worker_available_capacity", labels
        ) == 3

        await lease.release()

        assert REGISTRY.get_sample_value(
            "arcspot_worker_active_requests", labels
        ) == 0
        assert REGISTRY.get_sample_value(
            "arcspot_worker_utilization_ratio", labels
        ) == 0
        assert REGISTRY.get_sample_value(
            "arcspot_worker_available_capacity", labels
        ) == 4

        await orchestrator.unregister_worker(worker_id)

        for metric_name in (
            "arcspot_worker_active_requests",
            "arcspot_worker_max_concurrency",
            "arcspot_worker_utilization_ratio",
            "arcspot_worker_available_capacity",
        ):
            assert REGISTRY.get_sample_value(metric_name, labels) is None

    asyncio.run(scenario())


def test_routing_duration_metric_records_success_and_unavailable():
    async def scenario():
        count_name = "arcspot_worker_routing_duration_seconds_count"
        sum_name = "arcspot_worker_routing_duration_seconds_sum"

        before_count = REGISTRY.get_sample_value(count_name) or 0
        before_sum = REGISTRY.get_sample_value(sum_name) or 0

        registry, orchestrator = create_orchestrator()
        registry.register(
            WorkerRecord(
                "routing-duration-worker",
                FakeProvider("routing-duration-test"),
                health_status="HEALTHY",
            )
        )

        lease = await orchestrator.acquire()
        await lease.release()

        _, empty_orchestrator = create_orchestrator()

        with pytest.raises(NoAvailableWorker):
            await empty_orchestrator.acquire()

        after_count = REGISTRY.get_sample_value(count_name) or 0
        after_sum = REGISTRY.get_sample_value(sum_name) or 0

        assert after_count - before_count == 2
        assert after_sum > before_sum

    asyncio.run(scenario())

def test_orchestrator_selects_only_eligible_workers():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        for worker_id in ("worker-a", "worker-b", "worker-c"):
            registry.register(
                WorkerRecord(
                    worker_id,
                    FakeProvider("mock"),
                    health_status="HEALTHY",
                )
            )

        lease = await orchestrator.acquire(
            eligible_worker_ids={"worker-b", "worker-c"}
        )

        assert lease.worker.worker_id in {"worker-b", "worker-c"}
        assert registry.get("worker-a").active_requests == 0

        await lease.release()

    asyncio.run(scenario())


def test_orchestrator_rejects_empty_eligible_worker_set():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        registry.register(
            WorkerRecord(
                "worker-a",
                FakeProvider("mock"),
                health_status="HEALTHY",
            )
        )

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire(
                eligible_worker_ids=set()
            )

        assert registry.get("worker-a").active_requests == 0

    asyncio.run(scenario())


def test_eligible_workers_interact_with_excluded_workers():
    async def scenario():
        registry, orchestrator = create_orchestrator()

        for worker_id in ("worker-a", "worker-b", "worker-c"):
            registry.register(
                WorkerRecord(
                    worker_id,
                    FakeProvider("mock"),
                    health_status="HEALTHY",
                )
            )

        lease = await orchestrator.acquire(
            eligible_worker_ids={"worker-a", "worker-b"},
            exclude_worker_ids={"worker-a"},
        )

        assert lease.worker.worker_id == "worker-b"
        assert registry.get("worker-c").active_requests == 0

        await lease.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("worker_id", ["", " "])
def test_worker_record_rejects_empty_worker_id(worker_id):
    with pytest.raises(ValueError, match="worker_id"):
        WorkerRecord(worker_id, FakeProvider("mock"))


def test_worker_record_rejects_invalid_health_status():
    with pytest.raises(ValueError, match="inv"):
        WorkerRecord(
            "worker-invalid-health",
            FakeProvider("mock"),
            health_status="INVALID",
        )


def test_worker_record_rejects_active_requests_above_capacity():
    with pytest.raises(ValueError, match="Carga ativa excede"):
        WorkerRecord(
            "worker-over-capacity",
            FakeProvider("mock"),
            max_concurrency=2,
            active_requests=3,
        )


def test_registry_unregister_rejects_active_worker_directly():
    registry = WorkerRegistry()
    worker = WorkerRecord(
        "worker-registry-active",
        FakeProvider("mock"),
        max_concurrency=2,
        active_requests=1,
    )
    registry.register(worker)

    with pytest.raises(RuntimeError, match="ativas"):
        registry.unregister(worker.worker_id)

    assert registry.get(worker.worker_id) is worker


def test_registry_rejects_invalid_health_status():
    registry = WorkerRegistry()
    worker = WorkerRecord(
        "worker-health-validation",
        FakeProvider("mock"),
        health_status="HEALTHY",
    )
    registry.register(worker)

    with pytest.raises(ValueError, match="inv"):
        registry.set_health_status(worker.worker_id, "INVALID")

    assert worker.health_status == "HEALTHY"


def test_orchestrator_release_detects_inconsistent_active_counter():
    async def scenario():
        registry, orchestrator = create_orchestrator()
        worker = WorkerRecord(
            "worker-inconsistent-counter",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )
        registry.register(worker)

        with pytest.raises(RuntimeError, match="Contador de carga inconsistente"):
            await orchestrator._release(worker.worker_id)

        assert worker.active_requests == 0

    asyncio.run(scenario())


def test_registry_set_health_status_rejects_missing_worker():
    registry = WorkerRegistry()

    with pytest.raises(KeyError, match="não encontrado"):
        registry.set_health_status("missing-worker", "HEALTHY")


def test_remove_worker_capacity_metrics_attempts_all_metrics_and_preserves_first_error(
    monkeypatch,
):
    errors = [
        RuntimeError("first metric removal failure"),
        RuntimeError("second metric removal failure"),
    ]
    calls = []

    class FakeMetric:
        def __init__(self, name, error=None):
            self.name = name
            self.error = error

        def remove(self, *labels):
            calls.append((self.name, labels))
            if self.error is not None:
                raise self.error

    metrics = [
        FakeMetric("active", errors[0]),
        FakeMetric("max", errors[1]),
        FakeMetric("utilization"),
        FakeMetric("available"),
    ]

    monkeypatch.setattr(orchestration_module, "WORKER_ACTIVE_REQUESTS", metrics[0])
    monkeypatch.setattr(orchestration_module, "WORKER_MAX_CONCURRENCY", metrics[1])
    monkeypatch.setattr(orchestration_module, "WORKER_UTILIZATION", metrics[2])
    monkeypatch.setattr(orchestration_module, "WORKER_AVAILABLE_CAPACITY", metrics[3])

    worker = WorkerRecord("metrics-removal-errors-worker", FakeProvider("mock"))

    with pytest.raises(RuntimeError, match="first metric removal failure") as exc_info:
        orchestration_module._remove_worker_capacity_metrics(worker)

    assert exc_info.value is errors[0]
    assert [name for name, _ in calls] == [
        "active",
        "max",
        "utilization",
        "available",
    ]


def test_router_penalizes_higher_failure_rate_after_minimum_history():
    async def scenario():
        unreliable = WorkerRecord(
            "worker-unreliable",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )
        reliable = WorkerRecord(
            "worker-reliable",
            FakeProvider("mock"),
            health_status="HEALTHY",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [unreliable, reliable]
        )

        _record_successes(tracker, "worker-unreliable", "mock", 0.10)
        _record_successes(tracker, "worker-reliable", "mock", 0.12)

        for _ in range(3):
            tracker.record_failure("worker-unreliable", "mock", 0.15)

        lease = await orchestrator.acquire()
        assert lease.worker.worker_id == "worker-reliable"
        await lease.release()

    asyncio.run(scenario())


def test_router_preserves_cold_start_with_failure_history():
    async def scenario():
        worker_a = WorkerRecord(
            "worker-a",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
            active_requests=1,
        )
        worker_b = WorkerRecord(
            "worker-b",
            FakeProvider("mock"),
            max_concurrency=4,
            health_status="HEALTHY",
        )

        _, tracker, orchestrator = _build_performance_orchestrator(
            [worker_a, worker_b]
        )

        tracker.record_success("worker-a", "mock", 0.10)

        for _ in range(5):
            tracker.record_failure("worker-a", "mock", 0.20)

        lease = await orchestrator.acquire()
        assert lease.worker.worker_id == "worker-b"
        await lease.release()

    asyncio.run(scenario())


def test_router_restores_recovered_worker_after_failure_window():
    async def scenario():
        recovered = WorkerRecord(
            "worker-recovered", FakeProvider("mock"), health_status="HEALTHY"
        )
        steady = WorkerRecord(
            "worker-steady", FakeProvider("mock"), health_status="HEALTHY"
        )
        now = 0.0
        registry = WorkerRegistry()
        registry.register(recovered)
        registry.register(steady)
        tracker = WorkerPerformanceTracker(
            alpha=1.0, failure_window_seconds=60, clock=lambda: now
        )
        orchestrator = InferenceOrchestrator(registry, tracker)

        _record_successes(tracker, "worker-recovered", "mock", 0.10)
        _record_successes(tracker, "worker-steady", "mock", 0.12)

        for _ in range(3):
            tracker.record_failure("worker-recovered", "mock", 0.15)

        lease = await orchestrator.acquire()
        assert lease.worker is steady
        await lease.release()

        # The recovered worker gets no traffic, yet its failures still expire.
        now = 60.0

        lease = await orchestrator.acquire()
        assert lease.worker is recovered
        await lease.release()

    asyncio.run(scenario())
