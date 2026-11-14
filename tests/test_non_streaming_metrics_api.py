from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def metric_value(name, labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def test_non_streaming_records_real_generation_metrics(monkeypatch):
    async def complete(request):
        return {
            "content": "Resposta de teste",
            "model": request.model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 8,
                "total_tokens": 13,
            },
            "generation_duration_seconds": 2.0,
        }

    labels = {
        "provider": "mock",
    }

    histogram_labels = {
        "provider": "mock",
        "streaming": "false",
    }

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(provider, "complete", complete)

        tokens_before = metric_value(
            "arcspot_generation_tokens_total",
            labels,
        )

        duration_before = metric_value(
            "arcspot_generation_duration_seconds_count",
            histogram_labels,
        )

        throughput_before = metric_value(
            "arcspot_generation_tokens_per_second_count",
            histogram_labels,
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "test metrics"}
                ],
                "stream": False,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200

    payload = response.json()

    assert payload["choices"][0]["message"]["content"] == (
        "Resposta de teste"
    )
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"]["completion_tokens"] == 8

    assert metric_value(
        "arcspot_generation_tokens_total",
        labels,
    ) == tokens_before + 8

    assert metric_value(
        "arcspot_generation_duration_seconds_count",
        histogram_labels,
    ) == duration_before + 1

    assert metric_value(
        "arcspot_generation_tokens_per_second_count",
        histogram_labels,
    ) == throughput_before + 1
