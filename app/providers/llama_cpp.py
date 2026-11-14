import json
import time
from typing import AsyncIterator

import httpx

from app.providers.base import InferenceProvider
from app.schemas import ChatCompletionRequest


class LlamaCppProvider(InferenceProvider):
    """Adapter HTTP para o servidor OpenAI-compatible do llama.cpp."""

    name = "llama_cpp"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9931/v1",
        model: str = "Qwen2.5-0.5B-Instruct",
        timeout: float = 180.0,
        client: httpx.AsyncClient | None = None,
        stream_include_usage: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.stream_include_usage = stream_include_usage
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0)
        )

    def _payload(self, request: ChatCompletionRequest, stream: bool) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": stream,
        }
        # O suporte varia entre versões/servidores compatíveis com a API OpenAI.
        # Habilite apenas depois de confirmar que o build local aceita essa opção.
        if stream and self.stream_include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def generate_with_metadata(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict]:
        """Emite conteúdo e metadados finais sem confundir chunks com tokens."""
        url = f"{self.base_url}/chat/completions"
        payload = self._payload(request, stream=True)

        async with self.client.stream("POST", url, json=payload) as response:
            if response.is_error:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"llama.cpp HTTP {response.status_code}: {body[:1000]}"
                )

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue

                data = line[5:].strip()
                if data == "[DONE]":
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid SSE JSON received from llama.cpp: {data[:300]}"
                    ) from exc

                if "error" in event:
                    raise RuntimeError(str(event["error"]))

                usage = event.get("usage")
                if usage:
                    yield {"usage": usage}

                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield {"content": content}
                    if choice.get("finish_reason"):
                        yield {"finish_reason": choice["finish_reason"]}

    async def health_check(self) -> dict:
        """Consulta a saude do servidor sem consumir tokens de inferencia."""
        server_root = (
            self.base_url[:-3]
            if self.base_url.endswith("/v1")
            else self.base_url
        )
        url = f"{server_root}/health"

        response = await self.client.get(url, timeout=5.0)
        response.raise_for_status()

        try:
            details = response.json()
        except ValueError:
            details = {"response": response.text[:300]}

        return {
            "status": "ok",
            "provider": self.name,
            "http_status": response.status_code,
            "details": details,
        }

    async def generate(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        async for event in self.generate_with_metadata(request):
            content = event.get("content")
            if content:
                yield content

    async def complete(self, request: ChatCompletionRequest) -> dict:
        url = f"{self.base_url}/chat/completions"
        started_at = time.perf_counter()
        response = await self.client.post(
            url,
            json=self._payload(request, stream=False),
        )

        if response.is_error:
            raise RuntimeError(
                f"llama.cpp HTTP {response.status_code}: {response.text[:1000]}"
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]

            if not isinstance(message, dict):
                raise TypeError("Completion message must be an object")

            content = message.get("content") or ""

            if not isinstance(content, str):
                raise TypeError("Completion content must be a string")
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            raise RuntimeError(
                "Unexpected chat completion response from llama.cpp: "
                f"{response.text[:1000]}"
            ) from exc

        elapsed = time.perf_counter() - started_at
        usage = data.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        generation_duration = None
        timings = data.get("timings") or {}
        predicted_ms = timings.get("predicted_ms")
        if isinstance(predicted_ms, (int, float)) and predicted_ms > 0:
            generation_duration = predicted_ms / 1000.0

        return {
            "content": content,
            "model": data.get("model") or self.model,
            "finish_reason": choice.get("finish_reason") or "stop",
            "usage": usage,
            # Só expõe duração de geração se o servidor fornecer timing próprio.
            "generation_duration_seconds": generation_duration,
            "request_duration_seconds": elapsed,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
