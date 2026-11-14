import pytest

from app.providers.base import InferenceProvider
from app.schemas import ChatCompletionRequest


def make_request(model="test-model"):
    return ChatCompletionRequest(
        model=model,
        messages=[
            {"role": "user", "content": "Test inference"}
        ],
        max_tokens=16,
        temperature=0.2,
    )


class DummyProvider(InferenceProvider):
    name = "dummy"

    async def generate(self, request):
        yield "Hello "
        yield "from "
        yield "ARCSPOT"


class EmptyProvider(InferenceProvider):
    name = "empty"

    async def generate(self, request):
        if False:
            yield ""


def test_inference_provider_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        InferenceProvider()


@pytest.mark.asyncio
async def test_default_complete_concatenates_generated_chunks():
    provider = DummyProvider()
    request = make_request()

    result = await provider.complete(request)

    assert result == {
        "content": "Hello from ARCSPOT",
        "model": "test-model",
        "finish_reason": "stop",
        "usage": {},
    }


@pytest.mark.asyncio
async def test_default_complete_handles_empty_generation():
    provider = EmptyProvider()
    request = make_request("empty-model")

    result = await provider.complete(request)

    assert result == {
        "content": "",
        "model": "empty-model",
        "finish_reason": "stop",
        "usage": {},
    }


@pytest.mark.asyncio
async def test_base_generate_raises_not_implemented():
    provider = DummyProvider()

    with pytest.raises(NotImplementedError):
        await InferenceProvider.generate(provider, make_request())


@pytest.mark.asyncio
async def test_default_health_check_requires_implementation():
    provider = DummyProvider()

    with pytest.raises(
        NotImplementedError,
        match="Provider 'dummy' ainda nao implementa health_check",
    ):
        await provider.health_check()


@pytest.mark.asyncio
async def test_default_aclose_completes_without_error():
    provider = DummyProvider()

    result = await provider.aclose()

    assert result is None
