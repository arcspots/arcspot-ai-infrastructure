import asyncio

import httpx
import pytest

from app.providers.llama_cpp import LlamaCppProvider
from app.worker_health import WorkerHealthMonitor


class FakeProvider:
    name = "worker-health-test"

    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [])

    async def health_check(self):
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return {"status": "ok"}


@pytest.mark.asyncio
async def test_worker_starts_healthy():
    monitor = WorkerHealthMonitor(FakeProvider())

    result = await monitor.check_once()

    assert result["status"] == "HEALTHY"
    assert result["consecutive_failures"] == 0
    assert result["last_error"] is None
    assert result["latency_seconds"] >= 0


@pytest.mark.asyncio
async def test_slow_health_check_marks_worker_degraded():
    class SlowProvider(FakeProvider):
        async def health_check(self):
            await asyncio.sleep(0.02)
            return {"status": "ok"}

    monitor = WorkerHealthMonitor(
        SlowProvider(),
        degraded_latency_seconds=0.005,
    )

    result = await monitor.check_once()

    assert result["status"] == "DEGRADED"
    assert result["latency_seconds"] >= 0.005


@pytest.mark.asyncio
async def test_single_failure_marks_worker_degraded():
    provider = FakeProvider([RuntimeError("temporary failure")])
    monitor = WorkerHealthMonitor(
        provider,
        failure_threshold=2,
    )

    result = await monitor.check_once()

    assert result["status"] == "DEGRADED"
    assert result["consecutive_failures"] == 1
    assert "temporary failure" in result["last_error"]


@pytest.mark.asyncio
async def test_consecutive_failures_mark_worker_unhealthy():
    provider = FakeProvider([
        RuntimeError("failure one"),
        RuntimeError("failure two"),
    ])
    monitor = WorkerHealthMonitor(
        provider,
        failure_threshold=2,
    )

    first = await monitor.check_once()
    second = await monitor.check_once()

    assert first["status"] == "DEGRADED"
    assert second["status"] == "UNHEALTHY"
    assert second["consecutive_failures"] == 2


@pytest.mark.asyncio
async def test_success_after_failure_recovers_worker():
    provider = FakeProvider([
        RuntimeError("temporary failure"),
        {"status": "ok"},
    ])
    monitor = WorkerHealthMonitor(
        provider,
        failure_threshold=2,
    )

    await monitor.check_once()
    recovered = await monitor.check_once()

    assert recovered["status"] == "HEALTHY"
    assert recovered["consecutive_failures"] == 0
    assert recovered["last_error"] is None


@pytest.mark.asyncio
async def test_health_check_timeout_counts_as_failure():
    class HangingProvider(FakeProvider):
        async def health_check(self):
            await asyncio.sleep(1)
            return {"status": "ok"}

    monitor = WorkerHealthMonitor(
        HangingProvider(),
        timeout_seconds=0.01,
        failure_threshold=1,
    )

    result = await monitor.check_once()

    assert result["status"] == "UNHEALTHY"
    assert result["consecutive_failures"] == 1
    assert result["last_error"]


@pytest.mark.asyncio
async def test_monitor_start_and_stop():
    provider = FakeProvider()
    monitor = WorkerHealthMonitor(
        provider,
        interval_seconds=10,
    )

    monitor.start()
    await asyncio.sleep(0.02)

    assert monitor.snapshot()["status"] == "HEALTHY"
    assert monitor._task is not None
    assert not monitor._task.done()

    await monitor.stop()

    assert monitor._task is None


@pytest.mark.parametrize(
    "config",
    [
        {"interval_seconds": 0},
        {"timeout_seconds": 0},
        {"failure_threshold": 0},
        {"degraded_latency_seconds": 0},
    ],
)
def test_invalid_monitor_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        WorkerHealthMonitor(FakeProvider(), **config)


@pytest.mark.asyncio
async def test_llama_cpp_health_check_uses_server_health_endpoint():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"status": "ok"},
            request=request,
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
    provider = LlamaCppProvider(
        base_url="http://llama.test/v1",
        client=client,
    )

    result = await provider.health_check()

    assert result["status"] == "ok"
    assert result["provider"] == "llama_cpp"
    assert requests[0].method == "GET"
    assert str(requests[0].url) == "http://llama.test/health"

    await client.aclose()


@pytest.mark.asyncio
async def test_llama_cpp_health_check_rejects_http_errors():
    async def handler(request):
        return httpx.Response(
            503,
            json={"status": "loading"},
            request=request,
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
    provider = LlamaCppProvider(
        base_url="http://llama.test/v1",
        client=client,
    )

    with pytest.raises(httpx.HTTPStatusError):
        await provider.health_check()

    await client.aclose()
@pytest.mark.asyncio
async def test_health_check_timeout_can_be_suppressed_by_provider_cancellation():
    cancellation_received = asyncio.Event()
    release_provider = asyncio.Event()

    class CancellationResistantProvider(FakeProvider):
        async def health_check(self):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_received.set()

                # Simula um provider que demora a encerrar
                # mesmo depois de receber o cancelamento.
                await release_provider.wait()

                return {"status": "ok"}

    monitor = WorkerHealthMonitor(
        CancellationResistantProvider(),
        timeout_seconds=0.01,
            failure_threshold=1,
    )

    check_task = asyncio.create_task(monitor.check_once())

    try:
        await asyncio.wait_for(cancellation_received.wait(), timeout=1.0)

        # Mantem o provider bloqueado apos receber o cancelamento.
        await asyncio.sleep(0.05)

        assert not check_task.done()

        release_provider.set()
        result = await asyncio.wait_for(check_task, timeout=1.0)

        # Caracteriza o comportamento atual de asyncio.wait_for:
        # o provider suprimiu o cancelamento e retornou sucesso.
        assert result["status"] == "UNHEALTHY"
        assert result["consecutive_failures"] == 1
        assert "timed out" in result["last_error"]
        assert result["latency_seconds"] >= 0.05

    finally:
        release_provider.set()
        if not check_task.done():
            check_task.cancel()
            await asyncio.gather(check_task, return_exceptions=True)
