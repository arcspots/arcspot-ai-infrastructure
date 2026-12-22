"""Exercise the chat pipeline directly, without FastAPI or HTTP."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.admission import AdmissionController
from app.chat.completion import complete_chat
from app.chat.errors import ChatRequestError
from app.chat.service import ChatCompletionService
from app.chat.streaming import ChatCompletionStream
from app.circuit_breaker import CircuitBreaker, CircuitState
from app.orchestration import InferenceOrchestrator, WorkerRecord, WorkerRegistry
from app.schemas import ChatCompletionRequest
from app.worker_performance import WorkerPerformanceTracker


class FakeProvider:
    name = "pipeline-test"

    def __init__(self, *, content="ok", error=None, chunks_before_error=0):
        self.content = content
        self.error = error
        self.chunks_before_error = chunks_before_error
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {"content": self.content, "usage": {"completion_tokens": 1}}

    async def generate(self, request):
        self.calls += 1
        if self.error is not None:
            for _ in range(self.chunks_before_error):
                yield "partial"
            raise self.error
        yield self.content


class Gateway:
    """The real pipeline components around fake providers."""

    def __init__(self, allowed=True, **providers):
        registry = WorkerRegistry()
        self.tracker = WorkerPerformanceTracker()
        self.admission = AdmissionController(
            max_concurrency=1,
            max_queue_size=0,
            queue_timeout_seconds=1,
        )
        self.breakers = {}

        for worker_id, provider in providers.items():
            registry.register(
                WorkerRecord(
                    worker_id=worker_id,
                    provider=provider,
                    health_status="HEALTHY",
                )
            )
            self.breakers[worker_id] = CircuitBreaker(
                provider=provider.name,
                failure_threshold=1,
            )

        async def allow(client_id):
            return allowed, 2.4

        self.registry = registry
        self.service = ChatCompletionService(
            default_provider_name="pipeline-test",
            rate_limiter=SimpleNamespace(allow=allow),
            admission_controller=self.admission,
            orchestrator=InferenceOrchestrator(registry),
            worker_manager=SimpleNamespace(
                get_worker=lambda worker_id: SimpleNamespace(
                    circuit_breaker=self.breakers[worker_id]
                )
            ),
            performance_tracker=self.tracker,
        )

    async def prepare(self, *, stream=False):
        return await self.service.prepare(
            ChatCompletionRequest(
                messages=[{"role": "user", "content": "hello"}],
                stream=stream,
            ),
            client_id="client",
            diagnostic_id="diagnostic",
        )

    def assert_idle(self):
        assert self.admission.active == 0
        assert all(
            worker.active_requests == 0
            for worker in self.registry.list_workers()
        )


async def collect(execution):
    return [event async for event in ChatCompletionStream(execution).events()]


def payloads(events):
    assert events[-1] == "data: [DONE]\n\n"
    return [json.loads(event.removeprefix("data: ")) for event in events[:-1]]


@pytest.mark.asyncio
async def test_completion_fails_over_and_releases_everything():
    broken = FakeProvider(error=RuntimeError("down"))
    healthy = FakeProvider(content="served")
    gateway = Gateway(a=broken, b=healthy)

    response = await complete_chat(await gateway.prepare())

    assert response.choices[0]["message"]["content"] == "served"
    assert (broken.calls, healthy.calls) == (1, 1)
    assert gateway.breakers["a"].state == CircuitState.OPEN
    assert gateway.breakers["b"].state == CircuitState.CLOSED
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_completion_reports_502_when_every_worker_fails():
    gateway = Gateway(a=FakeProvider(error=RuntimeError("private detail")))

    with pytest.raises(ChatRequestError) as exc:
        await complete_chat(await gateway.prepare())

    assert exc.value.status_code == 502
    assert exc.value.detail == "Inference provider failed."
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_stream_fails_over_before_the_first_content():
    gateway = Gateway(
        a=FakeProvider(error=RuntimeError("down")),
        b=FakeProvider(content="served"),
    )

    events = payloads(await collect(await gateway.prepare(stream=True)))

    assert events[0]["choices"][0]["delta"] == {"content": "served"}
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_stream_does_not_replay_after_partial_content():
    healthy = FakeProvider(content="never sent")
    gateway = Gateway(
        a=FakeProvider(error=RuntimeError("down"), chunks_before_error=1),
        b=healthy,
    )

    events = payloads(await collect(await gateway.prepare(stream=True)))

    assert events[0]["choices"][0]["delta"] == {"content": "partial"}
    assert events[-1]["error"]["type"] == "inference_provider_error"
    assert healthy.calls == 0
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_closing_a_stream_early_releases_everything():
    gateway = Gateway(a=FakeProvider())
    events = ChatCompletionStream(await gateway.prepare(stream=True)).events()

    await anext(events)
    assert gateway.admission.active == 1
    await events.aclose()

    # A client disconnect is not a worker failure.
    assert gateway.breakers["a"].state == CircuitState.CLOSED
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_prepare_rejects_a_rate_limited_client_before_admission():
    gateway = Gateway(allowed=False, a=FakeProvider())

    with pytest.raises(ChatRequestError) as exc:
        await gateway.prepare()

    assert exc.value.status_code == 429
    assert exc.value.headers == {"Retry-After": "3"}
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_prepare_without_workers_releases_admission():
    gateway = Gateway()

    with pytest.raises(ChatRequestError) as exc:
        await gateway.prepare()

    assert exc.value.status_code == 503
    assert exc.value.headers == {"Retry-After": "1"}
    gateway.assert_idle()


@pytest.mark.asyncio
async def test_cancelled_completion_releases_everything():
    started = asyncio.Event()

    class BlockingProvider(FakeProvider):
        async def complete(self, request):
            started.set()
            await asyncio.Event().wait()

    gateway = Gateway(a=BlockingProvider())
    task = asyncio.create_task(complete_chat(await gateway.prepare()))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert gateway.breakers["a"].state == CircuitState.CLOSED
    gateway.assert_idle()
