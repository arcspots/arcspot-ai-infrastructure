import httpx
import pytest

from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


def make_payload():
    return {
        "model": "arcspot-timeout-test",
        "messages": [
            {"role": "user", "content": "Validate provider timeout"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_exception",
    [
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
    ],
    ids=["read-timeout", "connect-timeout"],
)
async def test_provider_timeout_opens_circuit_and_releases_resources(
    monkeypatch,
    timeout_exception,
):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "timeout-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker("timeout-primary")

        calls = 0

        async def timeout_provider(request):
            nonlocal calls
            calls += 1
            raise timeout_exception("Simulated HTTP timeout")

        monkeypatch.setattr(provider, "complete", timeout_provider)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            first_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert first_response.status_code == 502
            assert runtime.circuit_breaker.state == CircuitState.OPEN
            assert calls == 1

            second_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert second_response.status_code == 503
            assert calls == 1

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 1
        assert snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_exception",
    [
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
    ],
    ids=["stream-read-timeout", "stream-connect-timeout"],
)
async def test_streaming_timeout_reports_error_and_releases_resources(
    monkeypatch,
    timeout_exception,
):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "stream-timeout-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    async with app.router.lifespan_context(app):
        provider = app.state.provider
        runtime = app.state.worker_manager.get_worker(
            "stream-timeout-primary"
        )

        calls = 0

        async def timeout_stream(request):
            nonlocal calls
            calls += 1

            yield "partial response"

            raise timeout_exception("Simulated streaming timeout")

        monkeypatch.setattr(provider, "generate", timeout_stream)

        payload = make_payload()
        payload["stream"] = True

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=payload,
            )

        assert response.status_code == 200
        assert "partial response" in response.text
        assert "inference_provider_error" in response.text
        assert "[DONE]" in response.text

        assert calls == 1
        assert runtime.circuit_breaker.state == CircuitState.OPEN

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 1
        assert snapshot[0]["active_requests"] == 0
        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0
