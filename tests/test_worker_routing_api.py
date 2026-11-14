import asyncio
import os

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.providers.mock import MockProvider


def make_payload():
    return {
        "model": "arcspot-routing-test",
        "messages": [
            {"role": "user", "content": "Test simultaneous worker routing"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_gateway_routes_concurrent_requests_to_different_workers(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_ID", "routing-primary")
    monkeypatch.setenv("ARCSPOT_WORKER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3")

    entered_workers = asyncio.Queue()
    release_generation = asyncio.Event()

    async def controlled_completion(worker_id, request):
        await entered_workers.put(worker_id)
        await release_generation.wait()

        return {
            "content": f"response from {worker_id}",
            "model": request.model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
                "synthetic": True,
            },
        }

    async with app.router.lifespan_context(app):
        primary_provider = app.state.provider

        async def primary_complete(request):
            return await controlled_completion(
                "routing-primary",
                request,
            )

        monkeypatch.setattr(
            primary_provider,
            "complete",
            primary_complete,
        )

        secondary_provider = MockProvider()

        async def secondary_complete(request):
            return await controlled_completion(
                "routing-secondary",
                request,
            )

        monkeypatch.setattr(
            secondary_provider,
            "complete",
            secondary_complete,
        )

        await app.state.worker_manager.register_worker(
            worker_id="routing-secondary",
            provider=secondary_provider,
            max_concurrency=1,
        )

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            tasks = []

            try:
                first_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=make_payload(),
                    )
                )
                tasks.append(first_task)

                first_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=5,
                )

                second_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=make_payload(),
                    )
                )
                tasks.append(second_task)

                second_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=5,
                )

            finally:
                release_generation.set()

                if tasks:
                    await asyncio.gather(
                        *tasks,
                        return_exceptions=True,
                    )

            assert first_worker == "routing-primary"
            assert second_worker == "routing-secondary"
            assert first_worker != second_worker

            responses = [
                task.result()
                for task in tasks
            ]

            assert all(response.status_code == 200 for response in responses)

            bodies = [
                response.json()
                for response in responses
            ]

            contents = {
                body["choices"][0]["message"]["content"]
                for body in bodies
            }

            assert contents == {
                "response from routing-primary",
                "response from routing-secondary",
            }

        snapshot = await app.state.worker_manager.snapshot()

        assert len(snapshot) == 2
        assert all(
            worker["active_requests"] == 0
            for worker in snapshot
        )

        assert app.state.admission_controller.active == 0
