import asyncio
import math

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
    checked = asyncio.Event()

    class SignalingProvider(FakeProvider):
        async def health_check(self):
            result = await super().health_check()
            checked.set()
            return result

    provider = SignalingProvider()
    monitor = WorkerHealthMonitor(
        provider,
        interval_seconds=10,
    )

    monitor.start()

    await asyncio.wait_for(checked.wait(), timeout=1)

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
        {"interval_seconds": True},
        {"interval_seconds": math.nan},
        {"interval_seconds": math.inf},
        {"timeout_seconds": True},
        {"timeout_seconds": math.nan},
        {"timeout_seconds": math.inf},
        {"failure_threshold": True},
        {"failure_threshold": 1.5},
        {"degraded_latency_seconds": True},
        {"degraded_latency_seconds": math.nan},
        {"degraded_latency_seconds": math.inf},
    ],
)
def test_invalid_monitor_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        WorkerHealthMonitor(FakeProvider(), **config)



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

                # Simulate a provider that takes time to stop
                # even after receiving cancellation.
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

        # Keep the provider blocked after it receives cancellation.
        await asyncio.sleep(0.05)

        assert not check_task.done()

        release_provider.set()
        result = await asyncio.wait_for(check_task, timeout=1.0)

        # Characterize current asyncio.wait_for behavior:
        # the provider suppressed cancellation and returned success.
        assert result["status"] == "UNHEALTHY"
        assert result["consecutive_failures"] == 1
        assert "timed out" in result["last_error"]
        assert result["latency_seconds"] >= 0.045

    finally:
        release_provider.set()
        if not check_task.done():
            check_task.cancel()
            await asyncio.gather(check_task, return_exceptions=True)

@pytest.mark.parametrize(
    "config",
    [
        {"interval_seconds": 10**10000},
        {"timeout_seconds": 10**10000},
        {"degraded_latency_seconds": 10**10000},
    ],
)
def test_monitor_rejects_oversized_numeric_configuration(config):
    with pytest.raises(ValueError):
        WorkerHealthMonitor(FakeProvider(), **config)


@pytest.mark.asyncio
async def test_health_check_propagates_cancellation_without_recording_failure():
    started = asyncio.Event()

    class BlockingProvider(FakeProvider):
        async def health_check(self):
            started.set()
            await asyncio.Event().wait()

    monitor = WorkerHealthMonitor(BlockingProvider())
    task = asyncio.create_task(monitor.check_once())

    await asyncio.wait_for(started.wait(), timeout=1)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    snapshot = monitor.snapshot()

    assert snapshot["status"] == "UNKNOWN"
    assert snapshot["consecutive_failures"] == 0
    assert snapshot["last_checked_at"] is None
    assert snapshot["last_error"] is None


@pytest.mark.asyncio
async def test_monitor_start_does_not_create_duplicate_task():
    checked = asyncio.Event()

    class BlockingProvider(FakeProvider):
        async def health_check(self):
            checked.set()
            await asyncio.Event().wait()

    monitor = WorkerHealthMonitor(BlockingProvider())

    monitor.start()
    first_task = monitor._task

    await asyncio.wait_for(checked.wait(), timeout=1)

    monitor.start()

    assert monitor._task is first_task
    assert not first_task.done()

    await monitor.stop()

    assert monitor._task is None



@pytest.mark.asyncio
async def test_monitor_stop_preserves_task_after_repeated_cancellation():
    started = asyncio.Event()
    cancellation_received = asyncio.Event()
    release_provider = asyncio.Event()

    class CancellationResistantProvider(FakeProvider):
        async def health_check(self):
            started.set()

            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_received.set()

                while not release_provider.is_set():
                    try:
                        await release_provider.wait()
                    except asyncio.CancelledError:
                        continue

                return {"status": "ok"}

    monitor = WorkerHealthMonitor(
        CancellationResistantProvider(),
        interval_seconds=10,
    )

    monitor.start()
    original_task = monitor._task

    try:
        await asyncio.wait_for(started.wait(), timeout=1)

        stop_task = asyncio.create_task(monitor.stop())

        await asyncio.wait_for(
            cancellation_received.wait(),
            timeout=1,
        )

        # stop() may consume CancelledError from the monitored task.
        stop_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert not original_task.done()
        assert monitor._task is original_task

        release_provider.set()

        await asyncio.wait_for(monitor.stop(), timeout=1)

        assert original_task.done()
        assert monitor._task is None

    finally:
        release_provider.set()

        if not original_task.done():
            original_task.cancel()
            await asyncio.gather(original_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_monitor_stop_without_started_task_is_safe():
    monitor = WorkerHealthMonitor(FakeProvider())

    assert monitor._task is None

    await monitor.stop()

    assert monitor._task is None


@pytest.mark.asyncio
async def test_stop_does_not_resume_checks_after_provider_suppresses_cancellation():
    started = asyncio.Event()
    cancellation_received = asyncio.Event()
    release_provider = asyncio.Event()
    calls = 0

    class FinishingProvider(FakeProvider):
        async def health_check(self):
            nonlocal calls
            calls += 1
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_received.set()
                await release_provider.wait()
                return {"status": "ok"}

    monitor = WorkerHealthMonitor(FinishingProvider(), interval_seconds=10)
    monitor.start()
    original_task = monitor._task
    stop_task = None
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        stop_task = asyncio.create_task(monitor.stop())
        await asyncio.wait_for(cancellation_received.wait(), timeout=1)
        assert not stop_task.done()

        release_provider.set()
        await asyncio.wait_for(stop_task, timeout=1)

        assert original_task.done()
        assert monitor._task is None
        assert calls == 1
    finally:
        release_provider.set()
        if stop_task is not None and not stop_task.done():
            stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)
        if not original_task.done():
            original_task.cancel()
            await asyncio.gather(original_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_monitor_can_restart_after_stop_with_and_without_a_running_task():
    checked = asyncio.Event()
    calls = 0

    class CountingProvider(FakeProvider):
        async def health_check(self):
            nonlocal calls
            calls += 1
            checked.set()
            return {"status": "ok"}

    monitor = WorkerHealthMonitor(CountingProvider(), interval_seconds=10)
    await monitor.stop()
    previous_task = None
    try:
        for expected_calls in (1, 2):
            checked.clear()
            monitor.start()
            current_task = monitor._task
            assert current_task is not previous_task
            await asyncio.wait_for(checked.wait(), timeout=1)
            await asyncio.wait_for(monitor.stop(), timeout=1)
            assert current_task.done()
            assert monitor._task is None
            assert calls == expected_calls
            previous_task = current_task
    finally:
        await asyncio.wait_for(monitor.stop(), timeout=1)
