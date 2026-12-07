import json

import httpx
import pytest

from app.providers.llama_cpp import LlamaCppProvider
from app.schemas import ChatCompletionRequest


def make_request(**overrides):
    data = {
        "model": "arcspot-mock",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Explain distributed inference."},
        ],
        "max_tokens": 32,
        "temperature": 0.4,
    }
    data.update(overrides)
    return ChatCompletionRequest(**data)


def sse(*events):
    lines = []
    for event in events:
        if isinstance(event, str):
            lines.append(f"data: {event}\n")
        else:
            lines.append(f"data: {json.dumps(event)}\n")
    lines.append("data: [DONE]\n")
    return "".join(lines)


def make_provider(handler, **kwargs):
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = LlamaCppProvider(client=client, **kwargs)
    return provider, client


def test_payload_contains_openai_compatible_fields():
    provider = LlamaCppProvider(
        client=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        ))
    )

    payload = provider._payload(make_request(), stream=True)

    assert payload == {
        "model": "Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Explain distributed inference."},
        ],
        "temperature": 0.4,
        "max_tokens": 32,
        "stream": True,
    }


def test_payload_includes_usage_only_when_enabled():
    provider = LlamaCppProvider(
        client=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        )),
        stream_include_usage=True,
    )

    payload = provider._payload(make_request(), stream=True)

    assert payload["stream_options"] == {"include_usage": True}


def test_payload_does_not_include_usage_for_non_streaming():
    provider = LlamaCppProvider(
        client=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        )),
        stream_include_usage=True,
    )

    payload = provider._payload(make_request(), stream=False)

    assert "stream_options" not in payload
    assert payload["stream"] is False


@pytest.mark.asyncio
async def test_generate_with_metadata_streams_content_usage_and_finish_reason():
    body = sse(
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "world"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
        }},
    )

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        assert request.read()
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )

    provider, client = make_provider(handler)

    try:
        events = [
            event async for event in provider.generate_with_metadata(make_request())
        ]

        assert events == [
            {"content": "Hello "},
            {"content": "world"},
            {"finish_reason": "stop"},
            {"usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            }},
        ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_generate_with_metadata_emits_native_generation_duration():
    body = sse(
        {
            "choices": [
                {"delta": {"content": "Hello"}, "finish_reason": None}
            ]
        },
        {
            "choices": [],
            "timings": {"predicted_ms": 400},
        },
    )

    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )

    try:
        events = [
            event async for event in provider.generate_with_metadata(make_request())
        ]

        assert events == [
            {"content": "Hello"},
            {"generation_duration_seconds": 0.4},
        ]
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "predicted_ms",
    [
        0,
        -1,
        True,
        float("nan"),
        float("inf"),
        "400",
        None,
    ],
)
@pytest.mark.asyncio
async def test_generate_with_metadata_ignores_invalid_native_generation_duration(
    predicted_ms,
):
    body = sse(
        {
            "choices": [
                {"delta": {"content": "Hello"}, "finish_reason": None}
            ]
        },
        {
            "choices": [],
            "timings": {"predicted_ms": predicted_ms},
        },
    )

    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )

    try:
        events = [
            event async for event in provider.generate_with_metadata(make_request())
        ]

        assert events == [{"content": "Hello"}]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_generate_yields_only_content():
    body = sse(
        {"choices": [{"delta": {"content": "A"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "B"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        chunks = [
            chunk async for chunk in provider.generate(make_request())
        ]
        assert chunks == ["A", "B"]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_ignores_empty_lines_comments_and_non_data_lines():
    body = (
        ": keep-alive\n"
        "\n"
        "event: message\n"
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        "data: [DONE]\n"
    )

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        events = [
            event async for event in provider.generate_with_metadata(make_request())
        ]
        assert events == [{"content": "ok"}]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_invalid_json_raises_runtime_error():
    body = "data: {invalid-json}\n"

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(RuntimeError, match="Invalid SSE JSON"):
            _ = [
                event async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_provider_error_event_raises_runtime_error():
    body = sse({"error": {"message": "model unavailable"}})

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(RuntimeError, match="model unavailable"):
            _ = [
                event async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_http_error_includes_status_and_body():
    provider, client = make_provider(
        lambda request: httpx.Response(503, text="backend unavailable")
    )

    try:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            _ = [
                event async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_returns_server_details():
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "slots_idle": 1})

    provider, client = make_provider(handler)

    try:
        result = await provider.health_check()

        assert result == {
            "status": "ok",
            "provider": "llama_cpp",
            "http_status": 200,
            "details": {"status": "ok", "slots_idle": 1},
        }
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_supports_base_url_without_v1():
    def handler(request):
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok"})

    provider, client = make_provider(
        handler,
        base_url="http://llama.local",
    )

    try:
        result = await provider.health_check()
        assert result["status"] == "ok"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_returns_text_when_body_is_not_json():
    provider, client = make_provider(
        lambda request: httpx.Response(200, text="server ready")
    )

    try:
        result = await provider.health_check()
        assert result["details"] == {"response": "server ready"}
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_propagates_http_error():
    provider, client = make_provider(
        lambda request: httpx.Response(503, text="unavailable")
    )

    try:
        with pytest.raises(httpx.HTTPStatusError):
            await provider.health_check()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_returns_content_usage_and_timings():
    response_data = {
        "model": "qwen-local",
        "choices": [{
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
        },
        "timings": {"predicted_ms": 1250},
    }

    def handler(request):
        assert request.method == "POST"
        payload = json.loads(request.content)
        assert payload["stream"] is False
        return httpx.Response(200, json=response_data)

    provider, client = make_provider(handler)

    try:
        result = await provider.complete(make_request())

        assert result["content"] == "Hello"
        assert result["model"] == "qwen-local"
        assert result["finish_reason"] == "stop"
        assert result["usage"]["completion_tokens"] == 2
        assert result["generation_duration_seconds"] == 1.25
        assert result["request_duration_seconds"] >= 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_uses_default_model_and_finish_reason():
    response_data = {
        "choices": [{"message": {"content": "Fallback"}}],
    }

    provider, client = make_provider(
        lambda request: httpx.Response(200, json=response_data)
    )

    try:
        result = await provider.complete(make_request())
        assert result["content"] == "Fallback"
        assert result["model"] == "Qwen2.5-0.5B-Instruct"
        assert result["finish_reason"] == "stop"
        assert result["usage"] == {}
        assert result["generation_duration_seconds"] is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_without_positive_prediction_timing_returns_none():
    response_data = {
        "choices": [{
            "message": {"content": "Done"},
            "finish_reason": "length",
        }],
        "timings": {"predicted_ms": 0},
    }

    provider, client = make_provider(
        lambda request: httpx.Response(200, json=response_data)
    )

    try:
        result = await provider.complete(make_request())
        assert result["generation_duration_seconds"] is None
        assert result["finish_reason"] == "length"
    finally:
        await client.aclose()



@pytest.mark.parametrize(
    "timings",
    [
        {"predicted_ms": 0},
        {"predicted_ms": -1},
        {"predicted_ms": True},
        {"predicted_ms": float("nan")},
        {"predicted_ms": float("inf")},
        {"predicted_ms": "400"},
        {"predicted_ms": None},
        "invalid",
        [],
        400,
        True,
    ],
)
@pytest.mark.asyncio
async def test_complete_ignores_invalid_native_generation_timing(timings):
    response_data = {
        "choices": [{"message": {"content": "Done"}}],
        "timings": timings,
    }

    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            text=json.dumps(response_data),
            headers={"content-type": "application/json"},
        )
    )

    try:
        result = await provider.complete(make_request())

        assert result["content"] == "Done"
        assert result["generation_duration_seconds"] is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_http_error_includes_status_and_body():
    provider, client = make_provider(
        lambda request: httpx.Response(502, text="upstream failure")
    )

    try:
        with pytest.raises(RuntimeError, match="HTTP 502"):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "not-json",
        "{}",
        '{"choices":[]}',
        '{"choices":[{"message":null}]}',
        '{"choices":[{"message":{"content":123}}]}',
    ],
)
async def test_complete_rejects_invalid_response_shapes(body):
    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(RuntimeError, match="Unexpected chat completion"):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_aclose_closes_owned_client():
    provider = LlamaCppProvider()

    assert provider._owns_client is True
    assert not provider.client.is_closed

    await provider.aclose()

    assert provider.client.is_closed


@pytest.mark.asyncio
async def test_aclose_does_not_close_injected_client():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        )
    )
    provider = LlamaCppProvider(client=client)

    assert provider._owns_client is False

    await provider.aclose()

    assert not client.is_closed

    await client.aclose()


@pytest.mark.asyncio
async def test_stream_http_error_truncates_long_body():
    body = "x" * 1500
    provider, client = make_provider(
        lambda request: httpx.Response(500, text=body)
    )

    try:
        with pytest.raises(RuntimeError) as exc_info:
            _ = [
                event async for event in provider.generate_with_metadata(make_request())
            ]

        assert len(str(exc_info.value)) < 1100
        assert "HTTP 500" in str(exc_info.value)
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_exception",
    [
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
    ],
    ids=["connect-timeout", "read-timeout"],
)
async def test_complete_propagates_httpx_timeout(timeout_exception):
    def handler(request):
        raise timeout_exception("Simulated HTTP transport timeout")

    provider, client = make_provider(handler)

    try:
        with pytest.raises(timeout_exception):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_propagates_connect_timeout():
    def handler(request):
        raise httpx.ConnectTimeout("Simulated streaming connection timeout")

    provider, client = make_provider(handler)

    try:
        with pytest.raises(httpx.ConnectTimeout):
            _ = [
                event
                async for event in provider.generate_with_metadata(
                    make_request()
                )
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_propagates_read_timeout_after_partial_content():
    class TimeoutStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            )
            raise httpx.ReadTimeout("Simulated streaming read timeout")

        async def aclose(self):
            pass

    def handler(request):
        return httpx.Response(
            200,
            stream=TimeoutStream(),
            headers={"content-type": "text/event-stream"},
        )

    provider, client = make_provider(handler)

    try:
        events = []

        with pytest.raises(httpx.ReadTimeout):
            async for event in provider.generate_with_metadata(make_request()):
                events.append(event)

        assert events == [{"content": "partial"}]
    finally:
        await client.aclose()



@pytest.mark.asyncio
async def test_stream_rejects_incomplete_sse_response():
    import httpx

    from app.providers.llama_cpp import LlamaCppProvider
    from app.schemas import ChatCompletionRequest

    def handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"partial"},'
                '"finish_reason":null}]}\n\n'
            ).encode("utf-8"),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        provider = LlamaCppProvider(client=client)

        request = ChatCompletionRequest(
            model="arcspot-chat",
            messages=[
                {"role": "user", "content": "Test incomplete stream"}
            ],
            stream=True,
            max_tokens=8,
        )

        events = []

        with pytest.raises(RuntimeError, match="(?i)incomplete|completion|ended"):
            async for event in provider.generate_with_metadata(request):
                events.append(event)

        assert events == [{"content": "partial"}]
