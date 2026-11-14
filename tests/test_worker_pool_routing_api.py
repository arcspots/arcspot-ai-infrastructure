import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


def make_payload():
    return {
        "model": "arcspot-pool-routing-test",
        "messages": [
            {"role": "user", "content": "Test configured worker pool routing"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


@pytest.mark.asyncio
async def test_configured_pool_routes_concurrent_requests_to_distinct_workers(
    monkeypatch,
):
    monkeypatch.setenv(
        "ARCSPOT_WORKERS_JSON",
        json.dumps([
            {
                "worker_id": "pool-routing-a",
                "provider": "mock",
                "max_concurrency": 1,
            },
            {
                "worker_id": "pool-routing-b",
                "provider": "mock",
                "max_concurrency": 1,
            },
        ]),
    )
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS", "60")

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
        manager = app.state.worker_manager

        assert len(manager.list_workers()) == 2

        provider_a = manager.get_worker("pool-routing-a").provider
        provider_b = manager.get_worker("pool-routing-b").provider

        async def complete_a(request):
            return await controlled_completion("pool-routing-a", request)

        async def complete_b(request):
            return await controlled_completion("pool-routing-b", request)

        monkeypatch.setattr(provider_a, "complete", complete_a)
        monkeypatch.setattr(provider_b, "complete", complete_b)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            tasks = []

            try:
                tasks.append(
                    asyncio.create_task(
                        client.post(
                            "/v1/chat/completions",
                            json=make_payload(),
                        )
                    )
                )

                first_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=5,
                )

                tasks.append(
                    asyncio.create_task(
                        client.post(
                            "/v1/chat/completions",
                            json=make_payload(),
                        )
                    )
                )

                second_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=5,
                )

            finally:
                release_generation.set()

                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            assert first_worker == "pool-routing-a"
            assert second_worker == "pool-routing-b"
            assert first_worker != second_worker

            responses = [task.result() for task in tasks]

            assert all(response.status_code == 200 for response in responses)

            contents = {
                response.json()["choices"][0]["message"]["content"]
                for response in responses
            }

            assert contents == {
                "response from pool-routing-a",
                "response from pool-routing-b",
            }

        snapshot = await manager.snapshot()

        assert len(snapshot) == 2
        assert all(worker["active_requests"] == 0 for worker in snapshot)
        assert app.state.admission_controller.active == 0
        assert app.state.admission_controller.waiting == 0
