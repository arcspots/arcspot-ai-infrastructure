from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.schemas import ChatCompletionRequest


class InferenceProvider(ABC):
    """Common interface for inference engines."""

    name = "unknown"

    @abstractmethod
    async def generate(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Produces incremental content for streaming responses."""
        raise NotImplementedError

    async def complete(self, request: ChatCompletionRequest) -> dict:
        """
        Default non-streaming implementation.

        Providers that know actual token usage should override this method.
        """
        chunks = []
        async for chunk in self.generate(request):
            chunks.append(chunk)

        return {
            "content": "".join(chunks),
            "model": request.model,
            "finish_reason": "stop",
            "usage": {},
        }

    async def count_prompt_tokens(
        self,
        request: ChatCompletionRequest,
    ) -> int | None:
        """Return native prompt token count, or None if unsupported."""
        return None

    async def health_check(self) -> dict:
        """Checks provider availability without running inference."""
        raise NotImplementedError(
            f"Provider {self.name!r} ainda nao implementa health_check()."
        )

    async def aclose(self) -> None:
        """Releases external resources; providers without resources may keep the default."""
        return None
