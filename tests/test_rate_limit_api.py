import pytest

from httpx import ASGITransport, AsyncClient

from app.main import app


def make_payload():
    return {
        "model": "arcspot-mock",
        "messages": [
            {"role": "user", "content": "Test rate limiting"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_rejects_requests_above_rate_limit(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_CAPACITY", "1")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_REFILL_RATE", "0.01")
    monkeypatch.setenv("ARCSPOT_RATE_LIMIT_MAX_CLIENTS", "100")

    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_MAX_QUEUE_SIZE", "2")

    async with app.router.lifespan_context(app):

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            first_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            second_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert first_response.status_code == 200
            assert second_response.status_code == 429

            assert (
                second_response.json()["detail"]
                == "Rate limit exceeded. Try again later."
            )

            assert "retry-after" in second_response.headers
            assert int(second_response.headers["retry-after"]) >= 1

            assert app.state.admission_controller.active == 0
            assert app.state.admission_controller.waiting == 0