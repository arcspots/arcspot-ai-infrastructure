import json

import httpx
import pytest

from app.providers.ollama import OllamaProvider
from app.schemas import ChatCompletionRequest


def make_request(**overrides):
    data = {
        "model": "arcspot-test",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Explain inference routing."},
        ],
        "max_tokens": 32,
        "temperature": 0.4,
    }
    data.update(overrides)
    return ChatCompletionRequest(**data)


def ndjson(*events):
    return "\n".join(json.dumps(event) for event in events) + "\n"


def make_provider(handler, **kwargs):
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = OllamaProvider(client=client, **kwargs)
    return provider, client


def test_payload_uses_native_ollama_format():
    provider = OllamaProvider()

    payload = provider._payload(make_request(), stream=True)

    assert payload == {
        "model": "qwen2.5:0.5b",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Explain inference routing."},
        ],
        "stream": True,
        "options": {
            "temperature": 0.4,
            "num_predict": 32,
        },
    }


def test_payload_supports_non_streaming():
    provider = OllamaProvider(
        base_url="http://ollama.local/",
        model="llama3.2",
    )

    payload = provider._payload(make_request(), stream=False)

    assert provider.base_url == "http://ollama.local"
    assert payload["model"] == "llama3.2"
    assert payload["stream"] is False


def test_usage_converts_ollama_token_fields():
    usage = OllamaProvider._usage({
        "prompt_eval_count": 10,
        "eval_count": 5,
    })

    assert usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }


def test_usage_preserves_only_available_counts():
    assert OllamaProvider._usage({
        "eval_count": 5,
    }) == {
        "completion_tokens": 5,
    }

    assert OllamaProvider._usage({}) == {}


def test_generation_duration_converts_nanoseconds():
    duration = OllamaProvider._generation_duration({
        "eval_duration": 1_500_000_000,
    })

    assert duration == 1.5


def test_generation_duration_returns_none_without_positive_value():
    assert OllamaProvider._generation_duration({}) is None
    assert OllamaProvider._generation_duration({
        "eval_duration": 0,
    }) is None



@pytest.mark.parametrize(
    "duration_ns",
    [
        0,
        -1,
        True,
        float("nan"),
        float("inf"),
        "1500000000",
        None,
    ],
)
def test_generation_duration_ignores_invalid_values(duration_ns):
    assert OllamaProvider._generation_duration({
        "eval_duration": duration_ns,
    }) is None


@pytest.mark.asyncio
async def test_streaming_converts_ndjson_to_metadata_events():
    body = ndjson(
        {"message": {"role": "assistant", "content": "Hello "}, "done": False},
        {"message": {"content": "ARCSPOT"}, "done": False},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 2,
            "eval_duration": 1_250_000_000,
        },
    )

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/chat"

        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["model"] == "qwen2.5:0.5b"

        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/x-ndjson"},
        )

    provider, client = make_provider(handler)

    try:
        events = [
            event
            async for event in provider.generate_with_metadata(make_request())
        ]

        assert events == [
            {"content": "Hello "},
            {"content": "ARCSPOT"},
            {"finish_reason": "stop"},
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                }
            },
            {"generation_duration_seconds": 1.25},
        ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        ndjson(
            {"message": {"content": "Partial response"}, "done": False}
        ),
        "",
    ],
)
async def test_streaming_rejects_incomplete_generation(body):
    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="ended before completion",
        ):
            _ = [
                event
                async for event in provider.generate_with_metadata(
                    make_request()
                )
            ]
    finally:
        await client.aclose()



@pytest.mark.asyncio
async def test_generate_yields_only_content():
    body = ndjson(
        {"message": {"content": "Hello "}, "done": False},
        {"message": {"content": "world"}, "done": False},
        {"message": {"content": ""}, "done": True},
    )

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        chunks = [
            chunk async for chunk in provider.generate(make_request())
        ]

        assert chunks == ["Hello ", "world"]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_streaming_ignores_empty_lines():
    body = (
        "\n"
        + json.dumps({
            "message": {"content": "ok"},
            "done": False,
        })
        + "\n\n"
        + json.dumps({"done": True})
        + "\n"
    )

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        events = [
            event
            async for event in provider.generate_with_metadata(make_request())
        ]

        assert events == [{"content": "ok"}, {"finish_reason": "stop"}]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_streaming_invalid_json_raises_runtime_error():
    provider, client = make_provider(
        lambda request: httpx.Response(200, text="{invalid-json}\n")
    )

    try:
        with pytest.raises(RuntimeError, match="Invalid Ollama NDJSON"):
            _ = [
                event
                async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_streaming_provider_error_raises_runtime_error():
    body = ndjson({"error": "model unavailable"})

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(RuntimeError, match="model unavailable"):
            _ = [
                event
                async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_streaming_http_error_includes_status_and_body():
    provider, client = make_provider(
        lambda request: httpx.Response(
            503,
            text="Ollama unavailable",
        )
    )

    try:
        with pytest.raises(RuntimeError, match="Ollama HTTP 503"):
            _ = [
                event
                async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_returns_content_usage_and_timings():
    response_data = {
        "model": "qwen2.5:0.5b",
        "message": {
            "role": "assistant",
            "content": "Inference is working.",
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 20,
        "eval_count": 6,
        "eval_duration": 2_000_000_000,
    }

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/chat"

        payload = json.loads(request.content)
        assert payload["stream"] is False

        return httpx.Response(200, json=response_data)

    provider, client = make_provider(handler)

    try:
        result = await provider.complete(make_request())

        assert result["content"] == "Inference is working."
        assert result["model"] == "qwen2.5:0.5b"
        assert result["finish_reason"] == "stop"
        assert result["usage"] == {
            "prompt_tokens": 20,
            "completion_tokens": 6,
            "total_tokens": 26,
        }
        assert result["generation_duration_seconds"] == 2.0
        assert result["request_duration_seconds"] >= 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_uses_defaults_when_metadata_is_missing():
    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            json={
                "message": {"content": "Fallback response"},
            },
        )
    )

    try:
        result = await provider.complete(make_request())

        assert result["content"] == "Fallback response"
        assert result["model"] == "qwen2.5:0.5b"
        assert result["finish_reason"] == "stop"
        assert result["usage"] == {}
        assert result["generation_duration_seconds"] is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "not-json",
        "[]",
        "{}",
        '{"message":null}',
        '{"message":{"content":123}}',
    ],
)
async def test_complete_rejects_invalid_response_shapes(body):
    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Unexpected Ollama chat completion response",
        ):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_http_error_includes_status_and_body():
    provider, client = make_provider(
        lambda request: httpx.Response(502, text="upstream failure")
    )

    try:
        with pytest.raises(RuntimeError, match="Ollama HTTP 502"):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_complete_provider_error_raises_runtime_error():
    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            json={"error": "model not found"},
        )
    )

    try:
        with pytest.raises(RuntimeError, match="model not found"):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_returns_server_details():
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/tags"

        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:0.5b"}]},
        )

    provider, client = make_provider(handler)

    try:
        result = await provider.health_check()

        assert result == {
            "status": "ok",
            "provider": "ollama",
            "http_status": 200,
            "details": {
                "models": [{"name": "qwen2.5:0.5b"}],
            },
        }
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
async def test_aclose_closes_owned_client():
    provider = OllamaProvider()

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
    provider = OllamaProvider(client=client)

    assert provider._owns_client is False

    await provider.aclose()

    assert not client.is_closed

    await client.aclose()


@pytest.mark.asyncio
async def test_complete_propagates_connect_timeout():
    def handler(request):
        raise httpx.ConnectTimeout("Simulated connection timeout")

    provider, client = make_provider(handler)

    try:
        with pytest.raises(httpx.ConnectTimeout):
            await provider.complete(make_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stream_propagates_connect_timeout():
    def handler(request):
        raise httpx.ConnectTimeout("Simulated connection timeout")

    provider, client = make_provider(handler)

    try:
        with pytest.raises(httpx.ConnectTimeout):
            _ = [
                event
                async for event in provider.generate_with_metadata(make_request())
            ]
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("field", "expected_field"),
    [
        ("prompt_eval_count", "prompt_tokens"),
        ("eval_count", "completion_tokens"),
    ],
)
def test_usage_ignores_boolean_token_counts(field, expected_field):
    usage = OllamaProvider._usage({field: True})

    assert expected_field not in usage
    assert "total_tokens" not in usage


def test_generation_duration_ignores_extremely_large_integer():
    assert OllamaProvider._generation_duration({
        "eval_duration": 10**1000,
    }) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        ([], "Unexpected Ollama streaming response"),
        (
            {"message": ["invalid"]},
            "Unexpected Ollama message structure",
        ),
        (
            {"message": {"content": 123}},
            "Unexpected Ollama message content",
        ),
    ],
)
async def test_streaming_rejects_invalid_response_shapes(
    payload,
    expected_error,
):
    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            text=ndjson(payload),
        )
    )

    try:
        with pytest.raises(RuntimeError, match=expected_error):
            _ = [
                event
                async for event in provider.generate_with_metadata(
                    make_request()
                )
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_streaming_rejects_response_without_completion_event():
    body = ndjson({
        "message": {"content": "partial response"},
        "done": False,
    })

    provider, client = make_provider(
        lambda request: httpx.Response(200, text=body)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Ollama stream ended before completion",
        ):
            _ = [
                event
                async for event in provider.generate_with_metadata(
                    make_request()
                )
            ]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_health_check_falls_back_to_response_text_on_invalid_json():
    provider, client = make_provider(
        lambda request: httpx.Response(
            200,
            content=b"invalid-json-response",
            headers={"content-type": "application/json"},
        )
    )

    try:
        result = await provider.health_check()

        assert result == {
            "status": "ok",
            "provider": "ollama",
            "http_status": 200,
            "details": {
                "response": "invalid-json-response",
            },
        }
    finally:
        await client.aclose()

