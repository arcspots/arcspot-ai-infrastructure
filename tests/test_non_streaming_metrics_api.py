import pytest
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

    labels = {"provider": "mock"}
    histogram_labels = {"provider": "mock", "streaming": "false"}

    with TestClient(app) as client:
        provider = app.state.provider
        monkeypatch.setattr(provider, "complete", complete)

        tokens_before = metric_value(
            "arcspot_generation_tokens_total", labels
        )
        provider_duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            histogram_labels,
        )
        provider_throughput_before = metric_value(
            "arcspot_provider_generation_tokens_per_second_count",
            histogram_labels,
        )
        gateway_duration_before = metric_value(
            "arcspot_generation_duration_seconds_count",
            histogram_labels,
        )
        gateway_throughput_before = metric_value(
            "arcspot_generation_tokens_per_second_count",
            histogram_labels,
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [{"role": "user", "content": "test metrics"}],
                "stream": False,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["message"]["content"] == "Resposta de teste"
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"]["completion_tokens"] == 8

    assert metric_value(
        "arcspot_generation_tokens_total", labels
    ) == tokens_before + 8

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        histogram_labels,
    ) == provider_duration_before + 1

    assert metric_value(
        "arcspot_provider_generation_tokens_per_second_count",
        histogram_labels,
    ) == provider_throughput_before + 1

    # Non-streaming uses native timing without contaminating gateway metrics.
    assert metric_value(
        "arcspot_generation_duration_seconds_count",
        histogram_labels,
    ) == gateway_duration_before

    assert metric_value(
        "arcspot_generation_tokens_per_second_count",
        histogram_labels,
    ) == gateway_throughput_before


@pytest.mark.parametrize(
    "generation_duration",
    [
        True,
        False,
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        "2",
        None,
        pytest.param(10**10000, id="huge_integer"),
    ],
)
def test_non_streaming_ignores_invalid_generation_duration(
    monkeypatch,
    generation_duration,
):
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
            "generation_duration_seconds": generation_duration,
        }

    histogram_labels = {"provider": "mock", "streaming": "false"}

    metric_names = (
        "arcspot_provider_generation_duration_seconds_count",
        "arcspot_provider_generation_tokens_per_second_count",
        "arcspot_generation_duration_seconds_count",
        "arcspot_generation_tokens_per_second_count",
    )

    with TestClient(app) as client:
        provider = app.state.provider
        monkeypatch.setattr(provider, "complete", complete)

        before = {
            name: metric_value(name, histogram_labels)
            for name in metric_names
        }

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "test invalid timing"}
                ],
                "stream": False,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200

    for name in metric_names:
        assert metric_value(name, histogram_labels) == before[name]

def test_non_streaming_skips_provider_throughput_without_completion_tokens(
    monkeypatch,
):
    async def complete(request):
        return {
            "content": "Resposta sem tokens gerados",
            "model": request.model,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 0,
                "total_tokens": 5,
            },
            "generation_duration_seconds": 2.0,
        }

    labels = {"provider": "mock", "streaming": "false"}

    with TestClient(app) as client:
        provider = app.state.provider
        monkeypatch.setattr(provider, "complete", complete)

        duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            labels,
        )
        throughput_before = metric_value(
            "arcspot_provider_generation_tokens_per_second_count",
            labels,
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "test zero completion tokens"}
                ],
                "stream": False,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200
    assert response.json()["usage"]["completion_tokens"] == 0

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        labels,
    ) == duration_before + 1

    assert metric_value(
        "arcspot_provider_generation_tokens_per_second_count",
        labels,
    ) == throughput_before
