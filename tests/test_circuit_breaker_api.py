import pytest

from httpx import ASGITransport, AsyncClient

from app.main import app
from app.circuit_breaker import CircuitState


def make_payload(stream=False):
    return {
        "model": "arcspot-mock",
        "messages": [
            {"role": "user", "content": "Circuit breaker integration test"}
        ],
        "stream": stream,
        "max_tokens": 3,
    }


@pytest.mark.asyncio
async def test_non_streaming_provider_failure_opens_circuit(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    async with app.router.lifespan_context(app):
        provider = app.state.provider

        async def failing_complete(request):
            raise RuntimeError("simulated provider failure")

        monkeypatch.setattr(provider, "complete", failing_complete)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            second = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

        assert first.status_code == 502
        assert second.status_code == 503
        assert "retry-after" in second.headers
        assert app.state.circuit_breaker.state == CircuitState.OPEN
        assert app.state.admission_controller.active == 0


@pytest.mark.asyncio
async def test_streaming_provider_failure_opens_circuit(monkeypatch):
    import asyncio

    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "30")

    async def failing_generate(request):
        yield "partial response"
        raise RuntimeError("simulated streaming failure")

    lifespan = app.router.lifespan_context(app)
    entered = False

    try:
        await asyncio.wait_for(lifespan.__aenter__(), timeout=5)
        entered = True

        provider = app.state.provider
        monkeypatch.setattr(provider, "generate", failing_generate)

        client = AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        )

        try:
            first = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=make_payload(stream=True),
                ),
                timeout=10,
            )

            second = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json=make_payload(stream=True),
                ),
                timeout=10,
            )

            assert first.status_code == 200
            assert "inference_provider_error" in first.text
            assert second.status_code == 503
            assert app.state.circuit_breaker.state == CircuitState.OPEN
            assert app.state.admission_controller.active == 0

        finally:
            await asyncio.wait_for(client.aclose(), timeout=5)

    finally:
        if entered:
            await asyncio.wait_for(
                lifespan.__aexit__(None, None, None),
                timeout=5,
            )
@pytest.mark.asyncio
async def test_successful_stream_keeps_circuit_closed(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=make_payload(stream=True),
            )

        assert response.status_code == 200
        assert "data: [DONE]" in response.text
        assert app.state.circuit_breaker.state == CircuitState.CLOSED
        assert app.state.admission_controller.active == 0
