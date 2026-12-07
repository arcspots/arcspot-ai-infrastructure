import asyncio
import json

import httpx
import pytest

from app.providers.llama_cpp import LlamaCppProvider
from app.providers.mock import MockProvider
from app.schemas import ChatCompletionRequest


def make_request():
    return ChatCompletionRequest(
        messages=[
            {"role": "system", "content": "You are an expert."},
            {"role": "user", "content": "Explain KV cache."},
        ],
        max_tokens=32,
    )


@pytest.mark.asyncio
async def test_native_prompt_token_count():
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(request.url.path)

        if request.url.path == "/apply-template":
            assert payload == {
                "messages": [
                    {"role": "system", "content": "You are an expert."},
                    {"role": "user", "content": "Explain KV cache."},
                ],
            }

            return httpx.Response(
                200,
                json={"prompt": "formatted chat prompt"},
            )

        if request.url.path == "/tokenize":
            assert payload == {
                "content": "formatted chat prompt",
                "add_special": True,
                "parse_special": True,
            }

            return httpx.Response(
                200,
                json={"tokens": [10, 20, 30, 40]},
            )

        raise AssertionError("Unexpected endpoint")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        assert await provider.count_prompt_tokens(make_request()) == 4

    assert calls == ["/apply-template", "/tokenize"]


@pytest.mark.asyncio
async def test_unsupported_provider_returns_none():
    provider = MockProvider()

    assert await provider.count_prompt_tokens(make_request()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [{}, {"prompt": None}, {"prompt": 123}, {"prompt": ""}, []],
)
async def test_invalid_chat_template_response(payload):
    def handler(request):
        assert request.url.path == "/apply-template"
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        with pytest.raises(RuntimeError, match="chat template"):
            await provider.count_prompt_tokens(make_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        [],
        {"tokens": None},
        {"tokens": "invalid"},
        {"tokens": []},
        {"tokens": [True]},
        {"tokens": [-1]},
        {"tokens": [1.5]},
        {"tokens": ["10"]},
    ],
)
async def test_invalid_tokenizer_response(payload):
    def handler(request):
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "chat"})

        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        with pytest.raises(RuntimeError, match="native tokenizer"):
            await provider.count_prompt_tokens(make_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    ["/apply-template", "/tokenize"],
)
async def test_native_tokenizer_http_failure(endpoint):
    def handler(request):
        if request.url.path == endpoint:
            return httpx.Response(503)

        return httpx.Response(200, json={"prompt": "chat"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        with pytest.raises(RuntimeError, match="token counting failed"):
            await provider.count_prompt_tokens(make_request())


@pytest.mark.asyncio
async def test_native_tokenizer_timeout():
    def handler(request):
        raise httpx.ReadTimeout("Timeout", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        with pytest.raises(RuntimeError, match="token counting failed"):
            await provider.count_prompt_tokens(make_request())


@pytest.mark.asyncio
async def test_native_tokenizer_invalid_json():
    def handler(request):
        return httpx.Response(200, content=b"invalid-json")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        with pytest.raises(RuntimeError, match="token counting failed"):
            await provider.count_prompt_tokens(make_request())


@pytest.mark.asyncio
async def test_native_tokenizer_propagates_cancellation():
    entered = asyncio.Event()

    async def handler(request):
        entered.set()
        await asyncio.Future()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = LlamaCppProvider(client=client)

        task = asyncio.create_task(
            provider.count_prompt_tokens(make_request())
        )

        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
        finally:
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task
