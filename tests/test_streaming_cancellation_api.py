import asyncio

import pytest
from prometheus_client import REGISTRY
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


@pytest.mark.asyncio
async def test_cancelled_streaming_inference_releases_all_resources(
    monkeypatch,
):
    worker_id = "stream-cancellation-test-worker"

    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", worker_id)
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    first_chunk_sent = asyncio.Event()
    provider_cancelled = asyncio.Event()
    never_finish = asyncio.Event()

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        manager = app.state.worker_manager
        controller = app.state.admission_controller
        runtime = manager.get_worker(worker_id)

        async def blocking_generate(request):
            try:
                yield "partial response"
                first_chunk_sent.set()
                await never_finish.wait()
            except asyncio.CancelledError:
                provider_cancelled.set()
                raise

        monkeypatch.setattr(provider, "generate", blocking_generate)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            cancelled_before = REGISTRY.get_sample_value(
    "arcspot_inference_outcomes_total",
    {"provider": "mock", "outcome": "cancelled"},
) or 0

            attempt_cancelled_before = REGISTRY.get_sample_value(
                "arcspot_worker_inference_attempts_total",
                {
                    "provider": "mock",
                    "worker_id": worker_id,
                    "outcome": "cancelled",
                },
            ) or 0

            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-mock",
                        "messages": [
                            {"role": "user", "content": "Streaming cancellation test"}
                        ],
                        "stream": True,
                        "max_tokens": 4,
                    },
                )
            )

            await asyncio.wait_for(first_chunk_sent.wait(), timeout=3)

            assert controller.active == 1
            assert runtime.circuit_breaker.state == CircuitState.CLOSED

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)

            cancelled_after = REGISTRY.get_sample_value(
    "arcspot_inference_outcomes_total",
    {"provider": "mock", "outcome": "cancelled"},
) or 0
            assert cancelled_after == cancelled_before + 1

            attempt_cancelled_after = REGISTRY.get_sample_value(
                "arcspot_worker_inference_attempts_total",
                {
                    "provider": "mock",
                    "worker_id": worker_id,
                    "outcome": "cancelled",
                },
            ) or 0

            assert attempt_cancelled_after == attempt_cancelled_before + 1

        assert provider_cancelled.is_set()
        assert app.state.worker_performance_tracker.get_snapshot(
            worker_id, "mock"
        ) is None

        assert runtime.circuit_breaker.state == CircuitState.CLOSED
        assert runtime.circuit_breaker.failure_count == 0

        assert controller.active == 0
        assert controller.waiting == 0

        snapshot = await manager.snapshot()
        worker = next(
            item for item in snapshot
            if item["worker_id"] == worker_id
        )

        assert worker["active_requests"] == 0


@pytest.mark.asyncio
async def test_streaming_cancellation_calls_circuit_permit_abandon(
    monkeypatch,
):
    worker_id = "stream-abandon-spy-worker"

    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", worker_id)
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")

    first_chunk_sent = asyncio.Event()
    never_finish = asyncio.Event()

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker(worker_id)

        abandon_called = asyncio.Event()
        original_acquire = runtime.circuit_breaker.acquire

        async def tracked_acquire():
            permit = await original_acquire()
            original_abandon = permit.abandon

            async def tracked_abandon():
                abandon_called.set()
                await original_abandon()

            permit.abandon = tracked_abandon
            return permit

        async def blocking_generate(request):
            yield "partial response"
            first_chunk_sent.set()
            await never_finish.wait()

        monkeypatch.setattr(
            runtime.circuit_breaker,
            "acquire",
            tracked_acquire,
        )
        monkeypatch.setattr(
            provider,
            "generate",
            blocking_generate,
        )

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "arcspot-mock",
                        "messages": [
                            {"role": "user", "content": "abandon spy test"}
                        ],
                        "stream": True,
                        "max_tokens": 4,
                    },
                )
            )

            await asyncio.wait_for(first_chunk_sent.wait(), timeout=3)

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)

        assert abandon_called.is_set()
