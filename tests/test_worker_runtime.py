import asyncio

import httpx
import pytest

from app.worker_runtime import (
    WorkerRuntime,
    WorkerRuntimeState,
)


class FakeProvider:
    name = "mock"

    def __init__(self):
        self.checks = 0
        self.closed = False

    async def health_check(self):
        self.checks += 1
        return {
            "status": "ok",
            "provider": self.name,
        }

    async def generate(self, request):
        yield "fake response"

    async def aclose(self):
        self.closed = True


def test_runtime_initializes_isolated_components():
    provider = FakeProvider()

    runtime = WorkerRuntime(
        worker_id="worker-a",
        provider=provider,
    )

    assert runtime.state == WorkerRuntimeState.CREATED
    assert runtime.health_status == "UNKNOWN"
    assert runtime.health_monitor.worker_name == "worker-a"
    assert runtime.health_monitor.provider_name == "mock"
    assert runtime.circuit_breaker.provider == "worker-a:mock"


def test_runtime_validates_worker_identity():
    with pytest.raises(ValueError, match="worker_id"):
        WorkerRuntime("", FakeProvider())


def test_runtime_validates_capacity():
    with pytest.raises(ValueError, match="max_concurrency"):
        WorkerRuntime(
            "worker-a",
            FakeProvider(),
            max_concurrency=0,
        )


def test_runtime_starts_and_reports_initial_health():
    async def scenario():
        provider = FakeProvider()
        updates = []

        def on_update(worker_id, snapshot):
            updates.append((worker_id, snapshot["status"]))

        runtime = WorkerRuntime(
            "worker-a",
            provider,
            on_health_update=on_update,
        )

        snapshot = await runtime.start()

        assert runtime.state == WorkerRuntimeState.RUNNING
        assert snapshot["status"] == "HEALTHY"
        assert runtime.health_status == "HEALTHY"
        assert updates[0] == ("worker-a", "HEALTHY")

        await runtime.stop()

    asyncio.run(scenario())


def test_runtime_start_is_idempotent():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-a", provider)

        await runtime.start()
        checks_after_start = provider.checks

        await runtime.start()

        assert provider.checks == checks_after_start
        assert runtime.state == WorkerRuntimeState.RUNNING

        await runtime.stop()

    asyncio.run(scenario())


def test_runtime_periodically_updates_health():
    async def scenario():
        class RecoveringProvider(FakeProvider):
            async def health_check(self):
                self.checks += 1

                if self.checks == 1:
                    raise RuntimeError("temporary failure")

                return {"status": "ok"}

        provider = RecoveringProvider()
        recovered = asyncio.Event()

        def on_update(worker_id, snapshot):
            if snapshot["status"] == "HEALTHY":
                recovered.set()

        runtime = WorkerRuntime(
            "worker-recovery",
            provider,
            health_interval_seconds=0.01,
            health_failure_threshold=1,
            on_health_update=on_update,
        )

        first = await runtime.start()
        assert first["status"] == "UNHEALTHY"

        await asyncio.wait_for(recovered.wait(), timeout=1.0)

        assert runtime.health_status == "HEALTHY"
        assert provider.checks >= 2

        await runtime.stop()

    asyncio.run(scenario())


def test_runtime_supports_async_health_callback():
    async def scenario():
        provider = FakeProvider()
        updates = []

        async def on_update(worker_id, snapshot):
            updates.append(worker_id)

        runtime = WorkerRuntime(
            "worker-async-callback",
            provider,
            on_health_update=on_update,
        )

        await runtime.start()

        assert updates[0] == "worker-async-callback"

        await runtime.stop()

    asyncio.run(scenario())


def test_runtime_stop_closes_provider_and_monitor():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-a", provider)

        await runtime.start()
        task = runtime._health_task

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is True
        assert runtime._health_task is None
        assert task.done()

    asyncio.run(scenario())


def test_runtime_stop_is_idempotent():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-a", provider)

        await runtime.start()
        await runtime.stop()
        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is True

    asyncio.run(scenario())


def test_stopped_runtime_cannot_restart():
    async def scenario():
        runtime = WorkerRuntime("worker-a", FakeProvider())

        await runtime.start()
        await runtime.stop()

        with pytest.raises(RuntimeError, match="não pode iniciar"):
            await runtime.start()

    asyncio.run(scenario())
def test_runtime_health_callback_exception_does_not_stop_worker(caplog):
    async def scenario():
        provider = FakeProvider()

        def broken_callback(worker_id, snapshot):
            raise RuntimeError("callback failure")

        runtime = WorkerRuntime(
            "worker-callback-error",
            provider,
            on_health_update=broken_callback,
        )

        snapshot = await runtime.start()

        assert snapshot["status"] == "HEALTHY"
        assert runtime.state == WorkerRuntimeState.RUNNING

        await runtime.stop()

    asyncio.run(scenario())

    records = [r for r in caplog.records if r.name == "app.worker_runtime" and r.levelname == "ERROR"]
    assert records
    assert all(r.exc_info is None for r in records)
    assert all("RuntimeError" in r.getMessage() for r in records)
    assert all("worker-callback-error" in r.getMessage() for r in records)
    assert "callback failure" not in caplog.text


def test_runtime_start_recovers_after_repeated_cancellation_during_cleanup(
    monkeypatch,
):
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-repeated-start-cancel", provider)

        original_check = runtime.health_monitor.check_once
        original_wait = asyncio.wait

        check_started = asyncio.Event()
        allow_check = asyncio.Event()
        wait_started = asyncio.Event()
        allow_wait = asyncio.Event()

        async def blocked_check():
            check_started.set()
            await allow_check.wait()
            return await original_check()

        async def blocked_wait(tasks, timeout=None, **kwargs):
            wait_started.set()
            await allow_wait.wait()
            return await original_wait(
                tasks,
                timeout=timeout,
                **kwargs,
            )

        runtime.health_monitor.check_once = blocked_check
        start_task = asyncio.create_task(runtime.start())

        try:
            await asyncio.wait_for(check_started.wait(), timeout=2)

            with monkeypatch.context() as patch:
                patch.setattr(
                    "app.worker_runtime.asyncio.wait",
                    blocked_wait,
                )

                start_task.cancel()

                await asyncio.wait_for(
                    wait_started.wait(),
                    timeout=2,
                )

                # Second cancellation during start() cleanup.
                start_task.cancel()

                with pytest.raises(asyncio.CancelledError):
                    await start_task

            assert runtime.state == WorkerRuntimeState.FAILED
            monitor_task = runtime._health_task
            assert monitor_task is not None
            assert not monitor_task.done()
            assert provider.closed is False

            # The monitor task must remain recoverable through stop().
            allow_check.set()
            await runtime.stop()

            assert runtime.state == WorkerRuntimeState.STOPPED
            assert runtime._health_task is None
            assert monitor_task.done()
            assert provider.closed is True

        finally:
            allow_wait.set()
            allow_check.set()

            if not start_task.done():
                start_task.cancel()
                await asyncio.gather(
                    start_task,
                    return_exceptions=True,
                )

            if runtime.state != WorkerRuntimeState.STOPPED:
                await runtime.stop()

    asyncio.run(scenario())


def test_runtime_start_fails_when_initial_health_check_crashes():
    async def scenario():
        runtime = WorkerRuntime("worker-start-error", FakeProvider())

        async def broken_check():
            raise RuntimeError("health monitor crashed")

        runtime.health_monitor.check_once = broken_check

        with pytest.raises(RuntimeError, match="health monitor crashed"):
            await runtime.start()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._health_task is None
        assert runtime._stop_event.is_set()

    asyncio.run(scenario())


def test_runtime_stop_fails_when_monitor_does_not_finish(monkeypatch):
    async def scenario():
        runtime = WorkerRuntime(
            "worker-stop-timeout",
            FakeProvider(),
            health_interval_seconds=30,
        )

        await runtime.start()

        original_wait = asyncio.wait

        async def fake_wait(tasks, timeout=None, **kwargs):
            return set(), set(tasks)

        with monkeypatch.context() as patch:
            patch.setattr("app.worker_runtime.asyncio.wait", fake_wait)

            with pytest.raises(RuntimeError, match="encerrou"):
                await runtime.stop()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._health_task is not None

        runtime._stop_event.set()

        done, pending = await original_wait(
            {runtime._health_task},
            timeout=2,
        )

        for task in pending:
            task.cancel()

        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        assert done or not pending

    asyncio.run(scenario())


def test_runtime_stop_handles_monitor_task_exception():
    async def scenario():
        runtime = WorkerRuntime(
            "worker-monitor-error",
            FakeProvider(),
            health_interval_seconds=0.01,
        )

        original_check = runtime.health_monitor.check_once
        checks = 0
        failed = asyncio.Event()

        async def failing_second_check():
            nonlocal checks
            checks += 1

            if checks == 1:
                return await original_check()

            failed.set()
            raise RuntimeError("periodic monitor failure")

        runtime.health_monitor.check_once = failing_second_check

        await runtime.start()
        await asyncio.wait_for(failed.wait(), timeout=2)

        with pytest.raises(RuntimeError, match="periodic monitor failure"):
            await runtime.stop()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._health_task is None

    asyncio.run(scenario())


def test_runtime_stop_fails_when_provider_close_raises():
    async def scenario():
        class BrokenCloseProvider(FakeProvider):
            async def aclose(self):
                raise RuntimeError("provider close failure")

        provider = BrokenCloseProvider()
        runtime = WorkerRuntime("worker-close-error", provider)

        await runtime.start()

        with pytest.raises(RuntimeError, match="provider close failure"):
            await runtime.stop()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._provider_closed is False

    asyncio.run(scenario())

def test_runtime_stop_retries_after_provider_close_failure():
    async def scenario():
        class RetryCloseProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                if self.close_calls == 1:
                    raise RuntimeError("temporary provider close failure")
                self.closed = True

        provider = RetryCloseProvider()
        runtime = WorkerRuntime("worker-close-retry", provider)

        await runtime.start()

        with pytest.raises(
            RuntimeError,
            match="temporary provider close failure",
        ):
            await runtime.stop()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._provider_closed is False
        assert runtime._provider_close_task is None
        assert provider.close_calls == 1

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert runtime._provider_closed is True
        assert runtime._provider_close_task is None
        assert provider.close_calls == 2
        assert provider.closed is True

    asyncio.run(scenario())


def test_runtime_start_handles_missing_stop_event():
    async def scenario():
        runtime = WorkerRuntime("worker-no-stop-event", FakeProvider())

        async def broken_check():
            runtime._stop_event = None
            raise RuntimeError("health failure")

        runtime.health_monitor.check_once = broken_check

        with pytest.raises(RuntimeError, match="health failure"):
            await runtime.start()

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._health_task is None

    asyncio.run(scenario())


def test_runtime_start_handles_missing_health_task():
    async def scenario():
        runtime = WorkerRuntime("worker-no-task", FakeProvider())

        async def broken_check():
            runtime._health_task = None
            raise RuntimeError("health failure")

        runtime.health_monitor.check_once = broken_check

        with pytest.raises(RuntimeError, match="health failure"):
            await runtime.start()

        assert runtime.state == WorkerRuntimeState.FAILED

    asyncio.run(scenario())



def test_runtime_start_preserves_pending_monitor_after_timeout(monkeypatch):
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-start-wait-timeout", provider)

        monitor_release = asyncio.Event()
        created_tasks = []
        original_create_task = asyncio.create_task

        def capture_task(coro, *args, **kwargs):
            task = original_create_task(coro, *args, **kwargs)
            created_tasks.append(task)
            return task

        async def blocked_monitor(ready, stop_event):
            await monitor_release.wait()

        async def fake_wait_for(awaitable, timeout=None):
            raise asyncio.TimeoutError

        async def fake_wait(tasks, timeout=None, **kwargs):
            return set(), set(tasks)

        runtime._run_health_monitor = blocked_monitor

        with monkeypatch.context() as patch:
            patch.setattr("app.worker_runtime.asyncio.create_task", capture_task)
            patch.setattr("app.worker_runtime.asyncio.wait_for", fake_wait_for)
            patch.setattr("app.worker_runtime.asyncio.wait", fake_wait)

            with pytest.raises(asyncio.TimeoutError):
                await runtime.start()

        assert len(created_tasks) == 1
        task = created_tasks[0]

        assert runtime.state == WorkerRuntimeState.FAILED
        assert runtime._health_task is task
        assert not task.done()

        with monkeypatch.context() as patch:
            patch.setattr("app.worker_runtime.asyncio.wait", fake_wait)

            with pytest.raises(RuntimeError, match="não encerrou"):
                await runtime.stop()

        assert runtime._health_task is task
        assert not provider.closed

        monitor_release.set()
        await runtime.stop()

        assert task.done()
        assert runtime._health_task is None
        assert provider.closed
        assert runtime.state == WorkerRuntimeState.STOPPED

    asyncio.run(scenario())

def test_runtime_stop_handles_missing_stop_event():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-no-stop", provider)

        await runtime.start()

        task = runtime._health_task
        stop_event = runtime._stop_event

        runtime._stop_event = None

        # With no event or registered task, shutdown
        # must close the provider normally.
        runtime._health_task = None

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is True

        stop_event.set()
        await asyncio.wait_for(task, timeout=2)

    asyncio.run(scenario())


def test_runtime_stop_skips_missing_health_task():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-no-task-stop", provider)

        await runtime.start()

        task = runtime._health_task
        stop_event = runtime._stop_event

        stop_event.set()
        runtime._health_task = None

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is True

        await asyncio.wait_for(task, timeout=2)

    asyncio.run(scenario())


def test_runtime_stop_skips_already_closed_provider():
    async def scenario():
        provider = FakeProvider()
        runtime = WorkerRuntime("worker-already-closed", provider)

        await runtime.start()

        runtime._provider_closed = True

        await runtime.stop()

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert provider.closed is False
        assert runtime._provider_closed is True

    asyncio.run(scenario())


def test_runtime_stop_shields_httpx_client_close_from_cancellation():
    async def scenario():
        class BlockingTransport(httpx.AsyncBaseTransport):
            def __init__(self):
                self.close_started = asyncio.Event()
                self.allow_close = asyncio.Event()
                self.close_calls = 0
                self.closed = False

            async def handle_async_request(self, request):
                raise NotImplementedError

            async def aclose(self):
                self.close_calls += 1
                self.close_started.set()
                await self.allow_close.wait()
                self.closed = True

        transport = BlockingTransport()
        client = httpx.AsyncClient(transport=transport)

        class HttpxProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.client = client
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                await self.client.aclose()

        provider = HttpxProvider()
        runtime = WorkerRuntime("worker-httpx-close", provider)
        await runtime.start()

        stop_task = asyncio.create_task(runtime.stop())
        await asyncio.wait_for(transport.close_started.wait(), timeout=2)

        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert client.is_closed is True
        assert transport.closed is False
        assert transport.close_calls == 1
        assert runtime._provider_close_task is not None
        assert not runtime._provider_close_task.cancelled()
        assert provider.close_calls == 1

        transport.allow_close.set()
        await asyncio.wait_for(runtime.stop(), timeout=2)

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert runtime._provider_closed is True
        assert transport.closed is True
        assert transport.close_calls == 1
        assert provider.close_calls == 1
        assert runtime._provider_close_task is None

    asyncio.run(scenario())


def test_runtime_stop_recovers_after_provider_close_cancellation():
    async def scenario():
        class BlockingCloseProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.close_started = asyncio.Event()
                self.allow_close = asyncio.Event()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                self.close_started.set()
                await self.allow_close.wait()
                self.closed = True

        provider = BlockingCloseProvider()
        runtime = WorkerRuntime("worker-close-cancellation", provider)

        await runtime.start()

        stop_task = asyncio.create_task(runtime.stop())

        await asyncio.wait_for(
            provider.close_started.wait(),
            timeout=2,
        )

        stop_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert runtime.state == WorkerRuntimeState.STOPPING
        assert runtime._provider_closed is False
        assert provider.closed is False

        provider.allow_close.set()

        await asyncio.wait_for(runtime.stop(), timeout=2)

        assert runtime.state == WorkerRuntimeState.STOPPED
        assert runtime._provider_closed is True
        assert provider.closed is True
        assert provider.close_calls == 1

    asyncio.run(scenario())

def test_runtime_stop_recovers_after_cancellation_while_waiting_for_health_monitor(
    monkeypatch,
):
    async def scenario():
        class TrackingProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                await super().aclose()

        provider = TrackingProvider()
        runtime = WorkerRuntime("worker-stop-monitor-cancellation", provider)

        monitor_release = asyncio.Event()
        wait_started = asyncio.Event()
        original_wait = asyncio.wait

        async def blocked_monitor(ready, stop_event):
            ready.set_result({
                "status": "ok",
                "provider": provider.name,
            })
            await monitor_release.wait()

        async def observed_wait(tasks, timeout=None, **kwargs):
            wait_started.set()
            return await original_wait(
                tasks,
                timeout=timeout,
                **kwargs,
            )

        runtime._run_health_monitor = blocked_monitor
        stop_task = None

        try:
            await runtime.start()

            monitor_task = runtime._health_task
            assert monitor_task is not None
            assert not monitor_task.done()

            with monkeypatch.context() as patch:
                patch.setattr(
                    "app.worker_runtime.asyncio.wait",
                    observed_wait,
                )

                stop_task = asyncio.create_task(runtime.stop())

                await asyncio.wait_for(wait_started.wait(), timeout=2)

                stop_task.cancel()

                with pytest.raises(asyncio.CancelledError):
                    await stop_task

            assert runtime.state == WorkerRuntimeState.STOPPING
            assert runtime._health_task is monitor_task
            assert not monitor_task.done()
            assert provider.closed is False
            assert provider.close_calls == 0

            monitor_release.set()

            await asyncio.wait_for(runtime.stop(), timeout=2)

            assert monitor_task.done()
            assert runtime._health_task is None
            assert runtime.state == WorkerRuntimeState.STOPPED
            assert runtime._provider_closed is True
            assert provider.closed is True
            assert provider.close_calls == 1

        finally:
            monitor_release.set()

            if stop_task is not None and not stop_task.done():
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)

            if runtime.state != WorkerRuntimeState.STOPPED:
                await runtime.stop()

    asyncio.run(scenario())

