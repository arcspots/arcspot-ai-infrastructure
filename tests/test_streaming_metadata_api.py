import json

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def outcome_count(outcome):
    return REGISTRY.get_sample_value(
        "arcspot_inference_outcomes_total",
        {"provider": "mock", "outcome": outcome},
    ) or 0


def metric_value(name, labels):
    return REGISTRY.get_sample_value(name, labels) or 0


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
            "generation_duration_seconds": 0.4,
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

        # Capture values before inference to validate
        # the increments produced by this stream.
        ttft_before = metric_value(
            "arcspot_time_to_first_chunk_seconds_count",
            {"provider": "mock"},
        )
        interval_before = metric_value(
            "arcspot_stream_chunk_interarrival_seconds_count",
            {"provider": "mock"},
        )
        duration_before = metric_value(
            "arcspot_generation_duration_seconds_count",
            {"provider": "mock", "streaming": "true"},
        )
        chunks_before = metric_value(
            "arcspot_stream_chunks_total",
            {"provider": "mock"},
        )
        tokens_before = metric_value(
            "arcspot_generation_tokens_total",
            {"provider": "mock"},
        )
        throughput_before = metric_value(
            "arcspot_generation_tokens_per_second_count",
            {"provider": "mock", "streaming": "true"},
        )
        provider_duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            {"provider": "mock", "streaming": "true"},
        )
        provider_throughput_before = metric_value(
            "arcspot_provider_generation_tokens_per_second_count",
            {"provider": "mock", "streaming": "true"},
        )

        tracker = app.state.worker_performance_tracker
        original_record_success = tracker.record_success
        recorded_stream_latencies = []

        def record_success_spy(worker_id, provider_name, latency_seconds):
            recorded_stream_latencies.append(latency_seconds)
            return original_record_success(
                worker_id,
                provider_name,
                latency_seconds,
            )

        monkeypatch.setattr(tracker, "record_success", record_success_spy)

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
    assert len(recorded_stream_latencies) == 1
    assert isinstance(recorded_stream_latencies[0], float)
    assert recorded_stream_latencies[0] > 0

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        {"provider": "mock", "streaming": "true"},
    ) == provider_duration_before + 1

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_sum",
        {"provider": "mock", "streaming": "true"},
    ) >= 0.4

    assert metric_value(
        "arcspot_provider_generation_tokens_per_second_count",
        {"provider": "mock", "streaming": "true"},
    ) == provider_throughput_before + 1

    # Two content chunks produce one interval between them.
    assert metric_value(
        "arcspot_time_to_first_chunk_seconds_count",
        {"provider": "mock"},
    ) == ttft_before + 1

    assert metric_value(
        "arcspot_stream_chunk_interarrival_seconds_count",
        {"provider": "mock"},
    ) == interval_before + 1

    assert metric_value(
        "arcspot_generation_duration_seconds_count",
        {"provider": "mock", "streaming": "true"},
    ) == duration_before + 1

    assert metric_value(
        "arcspot_stream_chunks_total",
        {"provider": "mock"},
    ) == chunks_before + 2

    assert metric_value(
        "arcspot_generation_tokens_total",
        {"provider": "mock"},
    ) == tokens_before + 2

    assert metric_value(
        "arcspot_generation_tokens_per_second_count",
        {"provider": "mock", "streaming": "true"},
    ) == throughput_before + 1

def test_streaming_accepts_metadata_in_separate_events(monkeypatch):
    async def generate_with_metadata(request):
        yield {
            "content": "First",
            "usage": None,
            "finish_reason": None,
        }

        yield {
            "content": "",
            "usage": {
                "completion_tokens": 2,
                "prompt_tokens": 4,
                "total_tokens": 6,
            },
            "finish_reason": None,
            "generation_duration_seconds": 0.25,
        }

        yield {
            "content": " second",
            "usage": None,
            "finish_reason": "stop",
        }

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            generate_with_metadata,
            raising=False,
        )

        duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            {"provider": "mock", "streaming": "true"},
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "separate metadata events"}
                ],
                "stream": True,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200

    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]

    content_chunks = [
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

    assert content_chunks == ["First", " second"]
    assert usage_events == [{
        "completion_tokens": 2,
        "prompt_tokens": 4,
        "total_tokens": 6,
    }]
    assert len(final_events) == 1
    assert final_events[0]["choices"][0]["finish_reason"] == "stop"
    assert "[DONE]" in response.text

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        {"provider": "mock", "streaming": "true"},
    ) == duration_before + 1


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

        tracker = app.state.worker_performance_tracker
        original_record_success = tracker.record_success
        recorded_latencies = []

        def record_success_spy(worker_id, provider_name, latency_seconds):
            recorded_latencies.append(latency_seconds)
            return original_record_success(
                worker_id,
                provider_name,
                latency_seconds,
            )

        monkeypatch.setattr(tracker, "record_success", record_success_spy)

        interval_before = metric_value(
            "arcspot_stream_chunk_interarrival_seconds_count",
            {"provider": "mock"},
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
    assert len(recorded_latencies) == 1
    assert isinstance(recorded_latencies[0], float)
    assert recorded_latencies[0] > 0

    assert metric_value(
        "arcspot_stream_chunk_interarrival_seconds_count",
        {"provider": "mock"},
    ) == interval_before + 1


def test_provider_generation_metrics_ignore_streaming_failure(
    monkeypatch,
):
    async def generate_with_metadata(request):
        yield {
            "content": "partial response",
            "usage": {
                "completion_tokens": 2,
                "prompt_tokens": 5,
                "total_tokens": 7,
            },
            "finish_reason": None,
            "generation_duration_seconds": 0.4,
        }

        raise RuntimeError("simulated provider failure")

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            generate_with_metadata,
            raising=False,
        )

        failures_before = outcome_count("failure")

        provider_duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            {"provider": "mock", "streaming": "true"},
        )

        provider_throughput_before = metric_value(
            "arcspot_provider_generation_tokens_per_second_count",
            {"provider": "mock", "streaming": "true"},
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "test failed streaming"}
                ],
                "stream": True,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "partial response" in response.text
    assert "simulated provider failure" not in response.text
    assert "Inference provider failed." in response.text
    assert "[DONE]" in response.text

    assert outcome_count("failure") == failures_before + 1

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        {"provider": "mock", "streaming": "true"},
    ) == provider_duration_before

    assert metric_value(
        "arcspot_provider_generation_tokens_per_second_count",
        {"provider": "mock", "streaming": "true"},
    ) == provider_throughput_before

def test_streaming_ignores_extreme_provider_generation_duration(monkeypatch):
    async def generate_with_metadata(request):
        yield {
            "content": "Safe response",
            "usage": None,
            "finish_reason": "stop",
            "generation_duration_seconds": 10**10000,
        }

    with TestClient(app) as client:
        provider = app.state.provider

        monkeypatch.setattr(
            provider,
            "generate_with_metadata",
            generate_with_metadata,
            raising=False,
        )

        duration_before = metric_value(
            "arcspot_provider_generation_duration_seconds_count",
            {"provider": "mock", "streaming": "true"},
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "arcspot-mock",
                "messages": [
                    {"role": "user", "content": "extreme duration test"}
                ],
                "stream": True,
                "max_tokens": 8,
            },
        )

    assert response.status_code == 200
    assert "Safe response" in response.text
    assert "[DONE]" in response.text

    assert metric_value(
        "arcspot_provider_generation_duration_seconds_count",
        {"provider": "mock", "streaming": "true"},
    ) == duration_before
