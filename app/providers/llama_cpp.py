import json
import math
import time
from typing import AsyncIterator

import httpx

from app.providers.base import InferenceProvider
from app.schemas import ChatCompletionRequest


class LlamaCppProvider(InferenceProvider):
    """HTTP adapter for the OpenAI-compatible llama.cpp server."""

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
            timeout=httpx.Timeout(timeout, connect=10.0),
            trust_env=False,
            follow_redirects=False,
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
        # Support varies across versions and OpenAI-compatible servers.
        # Enable only after confirming that the local build accepts this option.
        if stream and self.stream_include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def generate_with_metadata(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict]:
        """Emits content and final metadata while keeping chunks distinct from tokens."""
        url = f"{self.base_url}/chat/completions"
        payload = self._payload(request, stream=True)

        async with self.client.stream("POST", url, json=payload) as response:
            if response.is_error:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"llama.cpp HTTP {response.status_code}: {body[:1000]}"
                )

            completed = False

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue

                data = line[5:].strip()
                if data == "[DONE]":
                    completed = True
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

                timings = event.get("timings")
                if isinstance(timings, dict):
                    predicted_ms = timings.get("predicted_ms")

                    if (
                        isinstance(predicted_ms, (int, float))
                        and not isinstance(predicted_ms, bool)
                        and math.isfinite(predicted_ms)
                        and predicted_ms > 0
                    ):
                        yield {
                            "generation_duration_seconds": predicted_ms / 1000.0
                        }

                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield {"content": content}
                    if choice.get("finish_reason"):
                        completed = True
                        yield {"finish_reason": choice["finish_reason"]}

            if not completed:
                raise RuntimeError(
                    "llama.cpp SSE stream ended before completion."
                )

    async def count_prompt_tokens(
        self,
        request: ChatCompletionRequest,
    ) -> int:
        """Count tokens using the engine's native chat template and tokenizer."""

        server_root = (
            self.base_url[:-3]
            if self.base_url.endswith("/v1")
            else self.base_url
        )

        messages = self._payload(
            request,
            stream=False,
        )["messages"]

        try:
            template_response = await self.client.post(
                f"{server_root}/apply-template",
                json={"messages": messages},
                timeout=10.0,
            )

            template_response.raise_for_status()
            template_data = template_response.json()

            if not isinstance(template_data, dict):
                raise RuntimeError("Invalid native chat template response")

            prompt = template_data.get("prompt")

            if not isinstance(prompt, str) or not prompt:
                raise RuntimeError("Invalid native chat template prompt")

            tokenizer_response = await self.client.post(
                f"{server_root}/tokenize",
                json={
                    "content": prompt,
                    "add_special": True,
                    "parse_special": True,
                },
                timeout=10.0,
            )

            tokenizer_response.raise_for_status()
            tokenizer_data = tokenizer_response.json()

            if not isinstance(tokenizer_data, dict):
                raise RuntimeError("Invalid native tokenizer response")

            tokens = tokenizer_data.get("tokens")

            if (
                not isinstance(tokens, list)
                or not tokens
                or any(
                    type(token) is not int or token < 0
                    for token in tokens
                )
            ):
                raise RuntimeError("Invalid native tokenizer token sequence")

            return len(tokens)

        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(
                "Native prompt token counting failed"
            ) from exc

    async def health_check(self) -> dict:
        """Checks server health without consuming inference tokens."""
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
        timings = data.get("timings")

        if isinstance(timings, dict):
            predicted_ms = timings.get("predicted_ms")

            if (
                isinstance(predicted_ms, (int, float))
                and not isinstance(predicted_ms, bool)
                and math.isfinite(predicted_ms)
                and predicted_ms > 0
            ):
                generation_duration = predicted_ms / 1000.0

        return {
            "content": content,
            "model": data.get("model") or self.model,
            "finish_reason": choice.get("finish_reason") or "stop",
            "usage": usage,
            # Expose generation duration only when the server supplies its own timing.
            "generation_duration_seconds": generation_duration,
            "request_duration_seconds": elapsed,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
