"""API key configuration, and the inference routes with and without keys."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.api_keys import hash_api_key, load_api_keys
from app.main import app

SECRET_A, SECRET_B = "secret-for-a", "secret-for-b"
CHAT = "/v1/chat/completions"
PROMPT = "x" * 40  # 10 estimated prompt tokens.


def entry(key_id="a", secret=SECRET_A, **limits):
    return {"id": key_id, "key_sha256": hash_api_key(secret), **limits}


def payload(**fields):
    return {
        "model": "arcspot-mock",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 2,
        **fields,
    }


def bearer(secret):
    return {"Authorization": f"Bearer {secret}"}


def sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0


@pytest.fixture
def gateway(monkeypatch):
    """Start the gateway with the given key entries."""
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_MOCK_TOKEN_DELAY_MS", "0")
    clients = []

    def start(*entries, **environ):
        monkeypatch.setenv(
            "ARCSPOT_API_KEYS_JSON", json.dumps(entries) if entries else ""
        )
        for name, value in environ.items():
            monkeypatch.setenv(name, value)

        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield start

    for client in clients:
        client.__exit__(None, None, None)


# ----------------------------------------------------------------- configuration


@pytest.mark.parametrize("raw", [None, "", "  \n"])
def test_unset_or_blank_variable_disables_keys(raw):
    environ = {} if raw is None else {"ARCSPOT_API_KEYS_JSON": raw}

    assert load_api_keys(environ) is None


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("{", "invalid JSON"),
        ([], "non-empty list"),
        ({}, "non-empty list"),
        (["a"], r"\[0\] must be an object"),
        ([entry(key="plain")], "unknown fields: \\['key'\\]"),
        ([entry(key_id="")], r"\[0\]\.id"),
        ([entry(key_id="a b")], r"\[0\]\.id"),
        ([entry(key_id="a\n")], r"\[0\]\.id"),
        ([{"id": "a"}], "key_sha256"),
        ([{"id": "a", "key_sha256": SECRET_A}], "key_sha256"),
        ([{"id": "a", "key_sha256": "A" * 64}], "key_sha256"),
        ([entry(rate_limit_capacity=0)], "rate_limit_capacity"),
        ([entry(rate_limit_capacity=1.5)], "rate_limit_capacity"),
        ([entry(rate_limit_refill_rate=0)], "rate_limit_refill_rate"),
        ([entry(rate_limit_refill_rate=True)], "rate_limit_refill_rate"),
        ([entry(rate_limit_refill_rate=10**400)], "rate_limit_refill_rate"),
        ([entry(daily_token_limit=0)], "daily_token_limit"),
        ([entry(daily_token_limit="100")], "daily_token_limit"),
        ([entry(), entry(secret=SECRET_B)], r"\[1\]\.id is duplicated"),
        ([entry(), entry("b")], r"\[1\]\.key_sha256 is duplicated"),
    ],
)
def test_invalid_configuration_is_rejected(config, message):
    raw = config if isinstance(config, str) else json.dumps(config)

    with pytest.raises(ValueError, match=message) as exc:
        load_api_keys({"ARCSPOT_API_KEYS_JSON": raw})

    assert hash_api_key(SECRET_A) not in str(exc.value)


def test_admin_token_cannot_be_an_api_key():
    environ = {
        "ARCSPOT_API_KEYS_JSON": json.dumps([entry()]),
        "ARCSPOT_ADMIN_TOKEN": SECRET_A,
    }

    with pytest.raises(ValueError, match="ARCSPOT_ADMIN_TOKEN"):
        load_api_keys(environ)


def test_limits_default_to_the_gateway_rate_limit():
    registry = load_api_keys(
        {
            "ARCSPOT_API_KEYS_JSON": json.dumps(
                [
                    entry(),
                    entry(
                        "b",
                        SECRET_B,
                        rate_limit_capacity=3,
                        rate_limit_refill_rate=0.5,
                        daily_token_limit=100,
                    ),
                ]
            )
        },
        default_capacity=7,
        default_refill_rate=2.0,
    )
    a = registry.authenticate(SECRET_A)
    b = registry.authenticate(SECRET_B)

    assert len(registry) == 2
    assert (a.rate_limiter.capacity, a.rate_limiter.refill_rate) == (7, 2.0)
    assert (b.rate_limiter.capacity, b.rate_limiter.refill_rate) == (3, 0.5)
    assert (a.token_quota.limit, b.token_quota.limit) == (None, 100)
    assert registry.authenticate("other") is None


def test_gateway_does_not_start_with_invalid_keys(gateway):
    with pytest.raises(ValueError, match="key_sha256"):
        gateway({"id": "a"})


def test_generated_key_matches_its_entry():
    script = Path(__file__).parents[1] / "scripts/generate_api_key.py"
    output = subprocess.run(
        [sys.executable, str(script), "team-a"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    secret = output[0].split(": ", 1)[1]
    generated = output[1].split(": ", 1)[1]

    registry = load_api_keys({"ARCSPOT_API_KEYS_JSON": f"[{generated}]"})

    assert registry.authenticate(secret).key_id == "team-a"


# ---------------------------------------------------------------- authentication


def test_without_keys_the_inference_routes_stay_open(gateway):
    client = gateway(ARCSPOT_RATE_LIMIT_CAPACITY="2")

    assert client.get("/v1/models").status_code == 200
    assert client.post(CHAT, json=payload()).status_code == 200
    # Clients that send a placeholder key keep working, limited by address.
    assert (
        client.post(CHAT, json=payload(), headers=bearer("any")).status_code
        == 200
    )
    assert client.post(CHAT, json=payload()).status_code == 429


@pytest.mark.parametrize(
    "headers",
    [
        {},
        bearer("wrong"),
        bearer(hash_api_key(SECRET_A)),
        {"Authorization": f"Basic {SECRET_A}"},
    ],
)
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", CHAT),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/unknown/availability"),
    ],
)
def test_inference_routes_reject_unknown_clients(
    gateway, headers, method, path
):
    client = gateway(entry())
    failures = sample("arcspot_api_key_auth_failures_total")

    response = client.request(
        method,
        path,
        headers=headers,
        json=payload(model="unknown") if method == "POST" else None,
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key."}
    assert response.headers["www-authenticate"] == "Bearer"
    assert sample("arcspot_api_key_auth_failures_total") == failures + 1


def test_valid_key_reaches_the_inference_routes(gateway):
    client = gateway(entry())
    headers = bearer(SECRET_A)

    assert client.get("/v1/models", headers=headers).status_code == 200
    assert client.post(CHAT, json=payload(), headers=headers).status_code == 200
    assert (
        client.post(
            CHAT, json=payload(stream=True), headers=headers
        ).status_code
        == 200
    )
    # Operational endpoints do not need a key.
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_api_keys_and_the_admin_token_are_not_interchangeable(gateway):
    admin_token = "admin-token-" + "x" * 32
    client = gateway(entry(), ARCSPOT_ADMIN_TOKEN=admin_token)

    assert (
        client.get("/admin/workers", headers=bearer(SECRET_A)).status_code
        == 401
    )
    assert (
        client.get("/v1/models", headers=bearer(admin_token)).status_code == 401
    )


# ---------------------------------------------------------------- per-key limits


def test_each_key_has_its_own_rate_limit(gateway):
    client = gateway(
        entry(rate_limit_capacity=1, rate_limit_refill_rate=0.01),
        entry("b", SECRET_B),
        # The address limit must not apply to authenticated clients.
        ARCSPOT_RATE_LIMIT_CAPACITY="3",
        ARCSPOT_RATE_LIMIT_REFILL_RATE="0.01",
    )

    def status(secret):
        return client.post(CHAT, json=payload(), headers=bearer(secret))

    assert status(SECRET_A).status_code == 200
    rejected = status(SECRET_A)
    assert rejected.status_code == 429
    assert rejected.json()["detail"] == "Rate limit exceeded. Try again later."
    assert int(rejected.headers["retry-after"]) >= 1
    assert [status(SECRET_B).status_code for _ in range(4)] == [
        200, 200, 200, 429,
    ]


def test_daily_token_limit_rejects_only_the_key_that_used_it(gateway):
    client = gateway(
        # One request reserves 10 prompt + 2 output tokens; the mock provider
        # reports 2 used.
        entry(daily_token_limit=13),
        entry("b", SECRET_B, daily_token_limit=13),
    )
    labels = {"key_id": "a"}
    tokens = sample("arcspot_api_key_tokens_total", labels)
    rejections = sample("arcspot_api_key_token_limit_rejected_total", labels)

    def send(secret):
        return client.post(CHAT, json=payload(), headers=bearer(secret))

    assert send(SECRET_A).status_code == 200
    rejected = send(SECRET_A)

    assert rejected.status_code == 429
    assert rejected.json()["detail"] == "Daily token limit exceeded."
    assert 1 <= int(rejected.headers["retry-after"]) <= 86_400
    assert send(SECRET_B).status_code == 200
    assert sample("arcspot_api_key_tokens_total", labels) == tokens + 2
    assert (
        sample("arcspot_api_key_token_limit_rejected_total", labels)
        == rejections + 1
    )
    assert app.state.admission_controller.active == 0


def quota():
    return app.state.api_keys.authenticate(SECRET_A).token_quota


def assert_charged(tokens):
    assert (quota().used_tokens, quota().reserved_tokens) == (tokens, 0)


def test_stream_without_usage_is_charged_by_estimate(gateway):
    client = gateway(entry())

    client.post(CHAT, json=payload(stream=True), headers=bearer(SECRET_A))

    # 10 estimated prompt tokens and one per content chunk.
    assert_charged(12)


def test_stream_with_usage_is_charged_as_reported(gateway, monkeypatch):
    client = gateway(entry())

    async def with_metadata(request):
        yield {"content": "one chunk"}
        yield {"usage": {"prompt_tokens": 5, "completion_tokens": 9}}

    monkeypatch.setattr(
        app.state.provider,
        "generate_with_metadata",
        with_metadata,
        raising=False,
    )
    client.post(CHAT, json=payload(stream=True), headers=bearer(SECRET_A))

    assert_charged(14)


@pytest.mark.parametrize(("chunks", "charged"), [(0, 0), (1, 11)])
def test_failed_stream_is_charged_only_for_delivered_content(
    gateway, monkeypatch, chunks, charged
):
    client = gateway(entry())

    async def interrupted(request):
        for _ in range(chunks):
            yield "partial"
        raise OSError("connection lost")

    monkeypatch.setattr(app.state.provider, "generate", interrupted)
    client.post(CHAT, json=payload(stream=True), headers=bearer(SECRET_A))

    assert_charged(charged)


def test_failed_or_rejected_requests_are_not_charged(gateway, monkeypatch):
    client = gateway(entry())

    async def broken(request):
        raise OSError("connection lost")

    monkeypatch.setattr(app.state.provider, "complete", broken)
    failed = client.post(CHAT, json=payload(), headers=bearer(SECRET_A))
    assert failed.status_code == 502
    assert_charged(0)

    client.portal.call(app.state.worker_manager.shutdown)
    rejected = client.post(CHAT, json=payload(), headers=bearer(SECRET_A))
    assert rejected.status_code == 503
    assert_charged(0)


def test_cancelled_completion_is_charged_its_whole_reservation(gateway):
    from app.chat.completion import complete_chat
    from app.chat.service import ChatCompletionService
    from app.schemas import ChatCompletionRequest

    client = gateway(entry())
    state = app.state

    async def cancel_while_generating():
        started = asyncio.Event()

        async def complete(request):
            started.set()
            await asyncio.Event().wait()

        state.provider.complete = complete
        service = ChatCompletionService(
            default_provider_name="mock",
            rate_limiter=state.rate_limiter,
            admission_controller=state.admission_controller,
            orchestrator=state.orchestrator,
            worker_manager=state.worker_manager,
            performance_tracker=state.worker_performance_tracker,
            token_quota=quota(),
        )
        execution = await service.prepare(
            ChatCompletionRequest(**payload()),
            client_id="a",
            diagnostic_id="d",
        )
        task = asyncio.create_task(complete_chat(execution))
        await started.wait()
        assert quota().reserved_tokens == 12
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    client.portal.call(cancel_while_generating)

    assert_charged(12)
    assert state.admission_controller.active == 0
