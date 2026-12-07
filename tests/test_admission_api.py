import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


def make_payload():
    return {
        "model": "arcspot-mock",
        "messages": [
            {"role": "user", "content": "Test inference admission control"}
        ],
        "stream": False,
        "max_tokens": 4,
    }


async def wait_for_counts(controller, active, waiting, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout

    while loop.time() < deadline:
        if controller.active == active and controller.waiting == waiting:
            return

        await asyncio.sleep(0.005)

    pytest.fail(
        f"Expected active={active}, waiting={waiting}; "
        f"got active={controller.active}, waiting={controller.waiting}"
    )


@pytest.mark.asyncio
async def test_gateway_rejects_when_queue_is_full(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("ARCSPOT_QUEUE_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "100")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKENS", "4")

    async with app.router.lifespan_context(app):
        controller = app.state.admission_controller
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            first_task = asyncio.create_task(
                client.post("/v1/chat/completions", json=make_payload())
            )

            await wait_for_counts(controller, active=1, waiting=0)

            second_task = asyncio.create_task(
                client.post("/v1/chat/completions", json=make_payload())
            )

            await wait_for_counts(controller, active=1, waiting=1)

            rejected_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert rejected_response.status_code == 503
            assert rejected_response.headers["retry-after"] == "1"

            first_response, second_response = await asyncio.gather(
                first_task,
                second_task,
            )

            assert first_response.status_code == 200
            assert second_response.status_code == 200

            assert controller.active == 0
            assert controller.waiting == 0


@pytest.mark.asyncio
async def test_gateway_returns_503_when_queue_wait_times_out(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("ARCSPOT_QUEUE_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "100")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKENS", "4")

    async with app.router.lifespan_context(app):
        controller = app.state.admission_controller
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            first_task = asyncio.create_task(
                client.post("/v1/chat/completions", json=make_payload())
            )

            await wait_for_counts(controller, active=1, waiting=0)

            timeout_response = await client.post(
                "/v1/chat/completions",
                json=make_payload(),
            )

            assert timeout_response.status_code == 503
            assert "timeout" in timeout_response.json()["detail"].lower()
            assert timeout_response.headers["retry-after"] == "1"

            await wait_for_counts(controller, active=1, waiting=0)

            first_response = await first_task

            assert first_response.status_code == 200
            assert controller.active == 0
            assert controller.waiting == 0

@pytest.mark.asyncio
async def test_streaming_request_holds_admission_slot_until_response_finishes(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("ARCSPOT_QUEUE_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "150")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKENS", "4")

    async with app.router.lifespan_context(app):
        controller = app.state.admission_controller
        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            streaming_payload = make_payload()
            streaming_payload["stream"] = True

            first_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=streaming_payload,
                )
            )

            # Wait for the first request to occupy the slot.
            await wait_for_counts(controller, active=1, waiting=0)

            # The second request must wait in the queue.
            second_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json=make_payload(),
                )
            )

            await wait_for_counts(controller, active=1, waiting=1)

            # The first request should still be streaming.
            assert not first_task.done()
            assert not second_task.done()
            assert controller.active == 1
            assert controller.waiting == 1

            first_response = await first_task

            assert first_response.status_code == 200
            assert "text/event-stream" in first_response.headers["content-type"]
            assert "data: [DONE]" in first_response.text

            # The second request must take the released slot.
            second_response = await second_task

            assert second_response.status_code == 200
            assert controller.active == 0
            assert controller.waiting == 0
