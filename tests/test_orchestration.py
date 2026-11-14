import asyncio

from prometheus_client import REGISTRY

import pytest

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

        # Um ?nico sucesso n?o deve ativar o roteamento por lat?ncia.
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
