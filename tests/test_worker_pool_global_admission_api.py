import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


def make_payload():
    return {
        "model": "arcspot-global-admission-test",
        "messages": [
            {"role": "user", "content": "Test global admission across workers"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


async def wait_for_counts(controller, active, waiting, timeout=3.0):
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
async def test_global_admission_limits_concurrency_across_worker_pool(monkeypatch):
    monkeypatch.setenv(
        "ARCSPOT_WORKERS_JSON",
        json.dumps([
            {
                "worker_id": "global-admission-a",
                "provider": "mock",
                "max_concurrency": 2,
            },
            {
                "worker_id": "global-admission-b",
                "provider": "mock",
                "max_concurrency": 2,
            },
        ]),
    )
    monkeypatch.setenv("ARCSPOT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("ARCSPOT_MAX_QUEUE_SIZE", "2")
    monkeypatch.setenv("ARCSPOT_QUEUE_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("ARCSPOT_WORKER_HEALTH_INTERVAL_SECONDS", "60")

    entered_workers = asyncio.Queue()
    release_first = asyncio.Event()
    release_second = asyncio.Event()

    active_generations = 0
    max_active_generations = 0
    generation_count = 0

    async def controlled_completion(worker_id, request):
        nonlocal active_generations
        nonlocal max_active_generations
        nonlocal generation_count

        generation_count += 1
        generation_index = generation_count

        active_generations += 1
        max_active_generations = max(
            max_active_generations,
            active_generations,
        )

        await entered_workers.put(worker_id)

        release_event = (
            release_first if generation_index == 1 else release_second
        )

        try:
            await release_event.wait()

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
        finally:
            active_generations -= 1

    async with app.router.lifespan_context(app):
        manager = app.state.worker_manager
        controller = app.state.admission_controller

        assert len(manager.list_workers()) == 2

        for worker_id in (
            "global-admission-a",
            "global-admission-b",
        ):
            provider = manager.get_worker(worker_id).provider

            async def controlled(request, current_id=worker_id):
                return await controlled_completion(current_id, request)

            monkeypatch.setattr(provider, "complete", controlled)

        transport = ASGITransport(app=app)

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            first_task = None
            second_task = None

            try:
                first_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=make_payload(),
                    )
                )

                first_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=3,
                )

                await wait_for_counts(
                    controller,
                    active=1,
                    waiting=0,
                )

                second_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=make_payload(),
                    )
                )

                await wait_for_counts(
                    controller,
                    active=1,
                    waiting=1,
                )

                # O segundo pedido ainda não pode alcançar nenhum worker.
                assert entered_workers.empty()
                assert active_generations == 1
                assert max_active_generations == 1

                release_first.set()

                second_worker = await asyncio.wait_for(
                    entered_workers.get(),
                    timeout=3,
                )

                await wait_for_counts(
                    controller,
                    active=1,
                    waiting=0,
                )

                assert active_generations == 1
                assert max_active_generations == 1

                release_second.set()

                first_response, second_response = await asyncio.gather(
                    first_task,
                    second_task,
                )

            finally:
                release_first.set()
                release_second.set()

                tasks = [
                    task
                    for task in (first_task, second_task)
                    if task is not None
                ]

                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            assert first_response.status_code == 200
            assert second_response.status_code == 200

            assert first_worker in {
                "global-admission-a",
                "global-admission-b",
            }
            assert second_worker in {
                "global-admission-a",
                "global-admission-b",
            }

            assert max_active_generations == 1
            assert active_generations == 0
            assert controller.active == 0
            assert controller.waiting == 0

        snapshot = await manager.snapshot()

        assert all(
            worker["active_requests"] == 0
            for worker in snapshot
        )
