import asyncio

from prometheus_client import REGISTRY

from app.worker_health import (
    WORKER_HEALTH_CHECKS,
    WorkerHealthMonitor,
)


class MetricsProvider:
    name = "metrics-provider"

    def __init__(self, should_fail=False):
        self.should_fail = should_fail

    async def health_check(self):
        if self.should_fail:
            raise RuntimeError("health check failed")
        return {"status": "ok"}


def test_success_metric_uses_worker_and_provider_labels():
    async def scenario():
        worker = "worker-metrics-success"
        provider = MetricsProvider()

        metric = WORKER_HEALTH_CHECKS.labels(
            worker, provider.name, "success"
        )
        before = metric._value.get()

        monitor = WorkerHealthMonitor(
            provider=provider,
            worker_name=worker,
        )

        snapshot = await monitor.check_once()

        assert snapshot["status"] == "HEALTHY"
        assert metric._value.get() == before + 1

    asyncio.run(scenario())


def test_failure_metric_uses_worker_and_provider_labels():
    async def scenario():
        worker = "worker-metrics-failure"
        provider = MetricsProvider(should_fail=True)

        metric = WORKER_HEALTH_CHECKS.labels(
            worker, provider.name, "failure"
        )
        before = metric._value.get()

        monitor = WorkerHealthMonitor(
            provider=provider,
            worker_name=worker,
        )

        snapshot = await monitor.check_once()

        assert snapshot["status"] == "DEGRADED"
        assert metric._value.get() == before + 1

    asyncio.run(scenario())


def test_remove_metrics_clears_all_worker_series():
    async def scenario():
        worker = "worker-health-cleanup"
        provider = MetricsProvider(should_fail=True)
        monitor = WorkerHealthMonitor(provider=provider, worker_name=worker)
        await monitor.check_once()

        labels = {"worker": worker, "provider": provider.name}
        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_status", labels
        ) is not None
        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_checks_total",
            {**labels, "result": "failure"},
        ) == 1.0

        monitor.remove_metrics()

        for metric in (
            "arcspot_worker_health_status",
            "arcspot_worker_health_latency_seconds",
            "arcspot_worker_health_consecutive_failures",
        ):
            assert REGISTRY.get_sample_value(metric, labels) is None

        assert REGISTRY.get_sample_value(
            "arcspot_worker_health_checks_total",
            {**labels, "result": "failure"},
        ) is None

    asyncio.run(scenario())
