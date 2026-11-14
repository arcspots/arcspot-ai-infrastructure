import json

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def outcome_count(outcome):
    return REGISTRY.get_sample_value(
        "arcspot_inference_outcomes_total",
        {"provider": "mock", "outcome": outcome},
    ) or 0


def test_streaming_with_metadata_preserves_content_usage_and_finish_reason(
    monkeypatch,
):
    async def generate_with_metadata(request):
        yield {
            "content": "",
            "usage": None,
            "finish_reason": None,
        }

        yield {
            "content": "Hello",
            "usage": None,
            "finish_reason": None,
        }

        yield {
            "content": " world",
            "usage": {
                "completion_tokens": 2,
                "prompt_tokens": 5,
                "total_tokens": 7,
            },
            "finish_reason": "length",
        }

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            generate_with_metadata,
            raising=False,
        )

        before = outcome_count("success")

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "test metadata streaming"}
                ],
                "stream": True,
                "max_tokens": 2,
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    events = [
        line.removeprefix("data: ")
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]

    payloads = [
        json.loads(event)
        for event in events
    ]

    content = [
        item["choices"][0]["delta"]["content"]
        for item in payloads
        if item.get("choices")
        and item["choices"][0].get("delta", {}).get("content")
    ]

    usage_events = [
        item["usage"]
        for item in payloads
        if item.get("usage")
    ]

    final_events = [
        item
        for item in payloads
        if item.get("choices")
        and item["choices"][0].get("finish_reason")
    ]

    assert content == ["Hello", " world"]

    assert usage_events == [
        {
            "completion_tokens": 2,
            "prompt_tokens": 5,
            "total_tokens": 7,
        }
    ]

    assert len(final_events) == 1
    assert final_events[0]["choices"][0]["finish_reason"] == "length"

    assert "data: [DONE]" in response.text
    assert outcome_count("success") == before + 1

def test_legacy_streaming_ignores_empty_chunks_and_preserves_content(
    monkeypatch,
):
    async def legacy_generate(request):
        yield ""
        yield "Legacy "
        yield None
        yield "streaming"
        yield ""

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            None,
            raising=False,
        )
        monkeypatch.setattr(
            provider,
            "generate",
            legacy_generate,
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "legacy streaming test"}
                ],
                "stream": True,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "Legacy " in response.text
    assert "streaming" in response.text
    assert "[DONE]" in response.text
