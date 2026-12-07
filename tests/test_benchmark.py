from __future__ import annotations

import asyncio

import httpx
import pytest
from scripts import benchmark

from scripts.benchmark import one_request, parse_args


def make_sse_response(events: list[dict], include_done: bool = True) -> str:
    lines = [
        f"data: {__import__('json').dumps(event)}"
        for event in events
    ]

    if include_done:
        lines.append("data: [DONE]")

    return "\n\n".join(lines) + "\n\n"


async def run_request(body: str) -> dict:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        return await one_request(
            client=client,
            url="http://benchmark.test",
            request_number=1,
            model="test-model",
            prompt="test",
            max_tokens=16,
        )


@pytest.mark.asyncio
async def test_one_request_accepts_completed_sse_stream():
    body = make_sse_response([
        {
            "choices": [
                {
                    "delta": {"content": "Hello"},
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {},
                    "finish_reason": "stop",
                }
            ]
        },
    ])

    result = await run_request(body)

    assert result["status"] == "ok"
    assert result["finish_reason"] == "stop"
    assert result["content_characters"] == 5


@pytest.mark.asyncio
async def test_one_request_rejects_stream_without_done_marker():
    body = make_sse_response(
        [
            {
                "choices": [
                    {
                        "delta": {"content": "Partial"},
                        "finish_reason": "stop",
                    }
                ]
            }
        ],
        include_done=False,
    )

    result = await run_request(body)

    assert result["status"] == "error"
    assert "incomplete" in result["error"].lower()


@pytest.mark.asyncio
async def test_one_request_rejects_done_without_finish_reason():
    body = make_sse_response([
        {
            "choices": [
                {
                    "delta": {"content": "Partial"},
                    "finish_reason": None,
                }
            ]
        }
    ])

    result = await run_request(body)

    assert result["status"] == "error"
    assert "finish_reason" in result["error"]

@pytest.mark.asyncio
async def test_one_request_rejects_http_error():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            text="Service Unavailable",
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        result = await one_request(
            client=client,
            url="http://benchmark.test",
            request_number=2,
            model="test-model",
            prompt="test",
            max_tokens=16,
        )

    assert result["status"] == "error"
    assert result["http_status"] == 503
    assert "HTTP 503" in result["error"]


@pytest.mark.asyncio
async def test_one_request_rejects_sse_provider_error():
    body = make_sse_response([
        {
            "error": {
                "message": "Provider unavailable",
                "type": "provider_error",
            }
        }
    ])

    result = await run_request(body)

    assert result["status"] == "error"
    assert "Provider stream error" in result["error"]

@pytest.mark.asyncio
async def test_one_request_rejects_malformed_sse_json():
    result = await run_request(
        'data: {"choices": [invalid]}\n\n'
        'data: [DONE]\n\n'
    )

    assert result["status"] == "error"
    assert "Invalid SSE JSON" in result["error"]

@pytest.mark.parametrize(
    "timeout",
    ["0", "-1", "nan", "inf", "-inf"],
)
def test_parse_args_rejects_invalid_timeout(monkeypatch, timeout):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--timeout", timeout],
    )

    with pytest.raises(SystemExit):
        parse_args()

@pytest.mark.asyncio


@pytest.mark.asyncio
async def test_open_loop_scheduler_preserves_arrivals_and_records_drops():
    active = 0
    peak_active = 0

    async def fake_request(index: int) -> dict:
        nonlocal active, peak_active

        active += 1
        peak_active = max(peak_active, active)

        try:
            await asyncio.sleep(0.05)
            return {"request_number": index + 1, "status": "ok"}
        finally:
            active -= 1

    results = await benchmark._run_open_loop_requests(
        request_count=6,
        concurrency=1,
        target_rps=200.0,
        request_factory=fake_request,
    )

    assert len(results) == 6
    assert peak_active == 1
    assert active == 0
    assert results[0]["status"] == "ok"
    assert all(item["status"] == "dropped" for item in results[1:])
    assert all(item["http_status"] is None for item in results[1:])
    assert [item["request_number"] for item in results] == list(range(1, 7))


@pytest.mark.asyncio
async def test_open_loop_rejects_extremely_large_integer_rate():
    async def fake_request(index: int) -> dict:
        return {"request_number": index + 1, "status": "ok"}

    with pytest.raises(ValueError, match="target_rps"):
        await benchmark._run_open_loop_requests(
            request_count=1,
            concurrency=1,
            target_rps=10**10000,
            request_factory=fake_request,
        )


@pytest.mark.asyncio
async def test_open_loop_scheduler_dispatches_requests_when_capacity_is_available():
    started = []

    async def fake_request(index: int) -> dict:
        started.append(index)
        await asyncio.sleep(0.001)
        return {"request_number": index + 1, "status": "ok"}

    results = await benchmark._run_open_loop_requests(
        request_count=4,
        concurrency=4,
        target_rps=20.0,
        request_factory=fake_request,
    )

    assert len(results) == 4
    assert len(started) == 4
    assert all(item["status"] == "ok" for item in results)


@pytest.mark.asyncio
async def test_open_loop_scheduler_cleans_tasks_when_parent_is_cancelled():
    active = 0
    cancelled = 0
    started = asyncio.Event()

    async def fake_request(index: int) -> dict:
        nonlocal active, cancelled

        active += 1
        started.set()

        try:
            await asyncio.Event().wait()
            return {"request_number": index + 1, "status": "ok"}
        except asyncio.CancelledError:
            cancelled += 1
            raise
        finally:
            active -= 1

    scheduler = asyncio.create_task(
        benchmark._run_open_loop_requests(
            request_count=10,
            concurrency=2,
            target_rps=100.0,
            request_factory=fake_request,
        )
    )

    await asyncio.wait_for(started.wait(), timeout=1)
    scheduler.cancel()

    with pytest.raises(asyncio.CancelledError):
        await scheduler

    assert active == 0
    assert cancelled >= 1

@pytest.mark.asyncio
async def test_bounded_scheduler_limits_workers_and_preserves_order():
    active = 0
    peak_active = 0

    async def fake_request(index: int) -> dict:
        nonlocal active, peak_active

        active += 1
        peak_active = max(peak_active, active)

        try:
            await asyncio.sleep(0.01)
            return {"request_number": index + 1}
        finally:
            active -= 1

    results = await benchmark._run_bounded_requests(
        request_count=12,
        concurrency=3,
        request_factory=fake_request,
    )

    assert peak_active == 3
    assert active == 0
    assert len(results) == 12
    assert [
        item["request_number"] for item in results
    ] == list(range(1, 13))

@pytest.mark.asyncio
async def test_bounded_scheduler_cancels_remaining_workers_after_failure():
    active = 0
    cancelled = 0
    started = asyncio.Event()

    async def fake_request(index: int) -> dict:
        nonlocal active, cancelled

        active += 1
        started.set()

        try:
            if index == 0:
                await started.wait()
                await asyncio.sleep(0)
                raise RuntimeError("simulated request failure")

            await asyncio.Event().wait()
            return {"request_number": index + 1}
        except asyncio.CancelledError:
            cancelled += 1
            raise
        finally:
            active -= 1

    with pytest.raises(RuntimeError, match="simulated request failure"):
        await benchmark._run_bounded_requests(
            request_count=10,
            concurrency=2,
            request_factory=fake_request,
        )

    assert active == 0
    assert cancelled == 1


@pytest.mark.asyncio
async def test_bounded_scheduler_cleans_workers_when_parent_is_cancelled():
    active = 0
    cancelled = 0
    both_started = asyncio.Event()

    async def fake_request(index: int) -> dict:
        nonlocal active, cancelled

        active += 1

        if active == 2:
            both_started.set()

        try:
            await asyncio.Event().wait()
            return {"request_number": index + 1}
        except asyncio.CancelledError:
            cancelled += 1
            raise
        finally:
            active -= 1

    scheduler = asyncio.create_task(
        benchmark._run_bounded_requests(
            request_count=10,
            concurrency=2,
            request_factory=fake_request,
        )
    )

    await asyncio.wait_for(both_started.wait(), timeout=1)
    scheduler.cancel()

    with pytest.raises(asyncio.CancelledError):
        await scheduler

    assert active == 0
    assert cancelled == 2


def test_parse_args_defaults_to_closed_loop(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["benchmark.py"])

    args = parse_args()

    assert args.rate is None


def test_parse_args_accepts_positive_rate(monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--rate", "12.5"],
    )

    args = parse_args()

    assert args.rate == 12.5


@pytest.mark.parametrize(
    "rate",
    ["0", "-1", "nan", "inf", "-inf"],
)
def test_parse_args_rejects_invalid_rate(monkeypatch, rate):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--rate", rate],
    )

    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.asyncio
async def test_run_benchmark_uses_open_loop_and_accounts_for_drops(monkeypatch):
    from types import SimpleNamespace

    calls = {"open": 0, "closed": 0}

    class FakeResourceMonitor:
        def __init__(self, **kwargs):
            pass

        async def start(self):
            pass

        async def stop(self):
            return None

    async def fake_open_loop(**kwargs):
        calls["open"] += 1
        assert kwargs["request_count"] == 2
        assert kwargs["concurrency"] == 1
        assert kwargs["target_rps"] == 10.0

        return [
            {
                "request_number": 1,
                "status": "ok",
                "latency_seconds": 0.5,
                "ttft_seconds": 0.1,
                "generation_seconds": 0.4,
                "mean_chunk_interval_seconds": 0.01,
                "content_chunks": 2,
                "content_characters": 10,
                "completion_tokens": 5,
                "prompt_tokens": 3,
                "total_tokens": 8,
                "finish_reason": "stop",
                "error": None,
            },
            {
                "request_number": 2,
                "status": "dropped",
                "http_status": None,
                "latency_seconds": None,
                "ttft_seconds": None,
                "generation_seconds": None,
                "mean_chunk_interval_seconds": None,
                "content_chunks": 0,
                "content_characters": 0,
                "completion_tokens": None,
                "prompt_tokens": None,
                "total_tokens": None,
                "finish_reason": None,
                "error": "Client concurrency limit reached.",
            },
        ]

    async def unexpected_closed_loop(**kwargs):
        calls["closed"] += 1
        raise AssertionError("Closed-loop scheduler must not be used.")

    monkeypatch.setattr(
        benchmark,
        "ResourceMonitor",
        FakeResourceMonitor,
    )
    monkeypatch.setattr(
        benchmark,
        "_run_open_loop_requests",
        fake_open_loop,
    )
    monkeypatch.setattr(
        benchmark,
        "_run_bounded_requests",
        unexpected_closed_loop,
    )

    args = SimpleNamespace(
        url="http://127.0.0.1:8001",
        requests=2,
        concurrency=1,
        rate=10.0,
        timeout=5.0,
        warmup=0,
        model="test-model",
        prompt="test",
        max_tokens=16,
        monitor_process=[],
        engine="test",
        hardware="test",
    )

    report = await benchmark.run_benchmark(args)

    assert calls == {"open": 1, "closed": 0}
    assert report["configuration"]["load_mode"] == "open"
    assert report["configuration"]["target_rps"] == 10.0
    assert report["summary"]["requests_total"] == 2
    assert report["summary"]["requests_successful"] == 1
    assert report["summary"]["requests_gateway_failed"] == 0
    assert report["summary"]["requests_dropped"] == 1
    assert report["summary"]["requests_failed"] == 1
    assert report["summary"]["drop_rate"] == 0.5

@pytest.mark.asyncio
async def test_one_request_captures_correlation_headers():
    body = make_sse_response([
        {
            "choices": [
                {
                    "delta": {"content": "Hello"},
                    "finish_reason": "stop",
                }
            ]
        }
    ])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=body,
            headers={
                "content-type": "text/event-stream",
                "x-request-id": "request-123",
                "x-diagnostic-id": "diagnostic-456",
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        result = await one_request(
            client=client,
            url="http://benchmark.test",
            request_number=1,
            model="test-model",
            prompt="test",
            max_tokens=16,
        )

    assert result["status"] == "ok"
    assert result["request_id"] == "request-123"
    assert result["diagnostic_id"] == "diagnostic-456"

