import asyncio
import os
from typing import AsyncIterator

from app.providers.base import InferenceProvider
from app.schemas import ChatCompletionRequest


class MockProvider(InferenceProvider):
    """Deterministic provider for validating the gateway without loading a model."""

    name = "mock"

    def __init__(self) -> None:
        self.token_delay_seconds = (
            int(os.getenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "35")) / 1000
        )
        self.default_tokens = int(os.getenv("ARCSPOT_MOCK_TOKENS", "24"))

    async def health_check(self) -> dict:
        """The mock provider does not depend on an external server."""
        return {"status": "ok", "provider": self.name, "source": "mock"}

    async def generate(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        user_text = request.messages[-1].content.strip()
        words = (user_text or "ARCSPOT inference test").split()
        target_count = min(request.max_tokens, self.default_tokens)

        # Synthetic chunks are not actual tokenizer tokens.
        for index in range(target_count):
            await asyncio.sleep(self.token_delay_seconds)
            yield f"{words[index % len(words)]} "

    async def complete(self, request: ChatCompletionRequest) -> dict:
        chunks = []
        async for chunk in self.generate(request):
            chunks.append(chunk)

        # The count is explicitly synthetic and used only for mock tests.
        return {
            "content": "".join(chunks),
            "model": request.model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": len(chunks),
                "total_tokens": len(chunks),
                "synthetic": True,
            },
        }
