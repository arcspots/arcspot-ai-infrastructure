import json
import math
import time
from typing import AsyncIterator

import httpx

from app.providers.base import InferenceProvider
from app.schemas import ChatCompletionRequest


class OllamaProvider(InferenceProvider):
    """Adapter for the native Ollama chat API."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:0.5b",
        timeout: float = 180.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            trust_env=False,
            follow_redirects=False,
        )

    def _payload(
        self,
        request: ChatCompletionRequest,
        stream: bool,
    ) -> dict:
        return {
            "model": self.model,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in request.messages
            ],
            "stream": stream,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

    @staticmethod
    def _usage(data: dict) -> dict:
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")

        usage = {}

        if (
            isinstance(prompt_tokens, int)
            and not isinstance(prompt_tokens, bool)
            and prompt_tokens >= 0
        ):
            usage["prompt_tokens"] = prompt_tokens

        if (
            isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and completion_tokens >= 0
        ):
            usage["completion_tokens"] = completion_tokens

        if usage:
            if "prompt_tokens" in usage and "completion_tokens" in usage:
                usage["total_tokens"] = (
                    usage["prompt_tokens"] + usage["completion_tokens"]
                )

        return usage

    @staticmethod
    def _generation_duration(data: dict) -> float | None:
        duration_ns = data.get("eval_duration")

        if (
            isinstance(duration_ns, bool)
            or not isinstance(duration_ns, (int, float))
        ):
            return None

        try:
            duration_value = float(duration_ns)
        except (OverflowError, TypeError, ValueError):
            return None

        if not math.isfinite(duration_value) or duration_value <= 0:
            return None

        return duration_value / 1_000_000_000

    async def generate_with_metadata(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[dict]:
        """Converts Ollama NDJSON streaming into ARCSPOT events."""

        payload = self._payload(request, stream=True)
        url = f"{self.base_url}/api/chat"

        async with self.client.stream(
            "POST",
            url,
            json=payload,
        ) as response:

            if response.is_error:
                body = (await response.aread()).decode(
                    "utf-8",
                    errors="replace",
                )

                raise RuntimeError(
                    f"Ollama HTTP {response.status_code}: {body[:1000]}"
                )

            completed = False

            async for line in response.aiter_lines():
                line = line.strip()

                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid Ollama NDJSON: {line[:300]}"
                    ) from exc

                if not isinstance(data, dict):
                    raise RuntimeError(
                        "Unexpected Ollama streaming response."
                    )

                if data.get("error"):
                    raise RuntimeError(str(data["error"]))

                message = data.get("message") or {}

                if not isinstance(message, dict):
                    raise RuntimeError(
                        "Unexpected Ollama message structure."
                    )

                content = message.get("content")

                if content is not None:
                    if not isinstance(content, str):
                        raise RuntimeError(
                            "Unexpected Ollama message content."
                        )

                    if content:
                        yield {"content": content}

                if data.get("done") is True:
                    completed = True
                    done_reason = data.get("done_reason") or "stop"

                    yield {
                        "finish_reason": done_reason,
                    }

                    usage = self._usage(data)

                    if usage:
                        yield {"usage": usage}

                    generation_duration = self._generation_duration(data)

                    if generation_duration is not None:
                        yield {
                            "generation_duration_seconds": generation_duration,
                        }

            if not completed:
                raise RuntimeError(
                    "Ollama stream ended before completion."
                )

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str]:
        async for event in self.generate_with_metadata(request):
            content = event.get("content")

            if content:
                yield content

    async def complete(
        self,
        request: ChatCompletionRequest,
    ) -> dict:
        """Runs non-streaming generation through the native Ollama API."""

        started_at = time.perf_counter()

        response = await self.client.post(
            f"{self.base_url}/api/chat",
            json=self._payload(request, stream=False),
        )

        if response.is_error:
            raise RuntimeError(
                f"Ollama HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Unexpected Ollama chat completion response."
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError(
                "Unexpected Ollama chat completion response."
            )

        if data.get("error"):
            raise RuntimeError(str(data["error"]))

        message = data.get("message")

        if not isinstance(message, dict):
            raise RuntimeError(
                "Unexpected Ollama chat completion response."
            )

        content = message.get("content")

        if not isinstance(content, str):
            raise RuntimeError(
                "Unexpected Ollama chat completion response."
            )

        elapsed = time.perf_counter() - started_at

        return {
            "content": content,
            "model": data.get("model") or self.model,
            "finish_reason": data.get("done_reason") or "stop",
            "usage": self._usage(data),
            "generation_duration_seconds": self._generation_duration(data),
            "request_duration_seconds": elapsed,
        }

    async def health_check(self) -> dict:
        """Checks Ollama server availability."""

        response = await self.client.get(
            f"{self.base_url}/api/tags",
        )

        response.raise_for_status()

        try:
            details = response.json()
        except ValueError:
            details = {
                "response": response.text[:500],
            }

        return {
            "status": "ok",
            "provider": self.name,
            "http_status": response.status_code,
            "details": details,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
