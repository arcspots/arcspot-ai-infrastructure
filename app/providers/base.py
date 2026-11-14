from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.schemas import ChatCompletionRequest


class InferenceProvider(ABC):
    """Contrato comum para engines de inferência."""

    name = "unknown"

    @abstractmethod
    async def generate(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Produz conteúdo incrementalmente para respostas em streaming."""
        raise NotImplementedError

    async def complete(self, request: ChatCompletionRequest) -> dict:
        """
        Implementação padrão não-streaming.

        Providers que conhecem o uso real de tokens devem sobrescrever este método.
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

    async def health_check(self) -> dict:
        """Verifica a disponibilidade do provider sem executar inferencia."""
        raise NotImplementedError(
            f"Provider {self.name!r} ainda nao implementa health_check()."
        )

    async def aclose(self) -> None:
        """Libera recursos externos; providers sem recursos podem manter o padrão."""
        return None
