import pytest
from pydantic import ValidationError

from app.admin.schemas import WorkerRegistrationRequest


def valid_payload():
    return {
        "worker_id": "test-worker",
        "endpoint": "http://127.0.0.1:9931/v1",
        "models": [{"id": "test-model", "model_name": "internal-model"}],
    }


@pytest.mark.parametrize("overrides", [
    {"worker_id": ""},
    {"worker_id": "../worker"},
    {"worker_id": "worker name"},
    {"worker_id": "a" * 129},
    {"provider": "ollama"},
    {"provider": "mock"},
    {"endpoint": ""},
    {"max_concurrency": 0},
    {"max_concurrency": 33},
    {"max_concurrency": True},
    {"max_concurrency": "2"},
    {"lease_ttl_seconds": 4},
    {"lease_ttl_seconds": 3601},
    {"lease_ttl_seconds": float("inf")},
    {"lease_ttl_seconds": float("nan")},
    {"lease_ttl_seconds": True},
    {"models": []},
    {"models": [{"id": "", "model_name": "internal"}]},
    {"models": [{"id": "test", "model_name": ""}]},
    {"models": [{"id": "a", "model_name": "a"}, {"id": "b", "model_name": "b"}]},
    {"models": [{"id": "test", "model_name": "internal", "unknown": True}]},
    {"models": [{"id": "test", "model_name": "internal", "capabilities": {"streaming": "true"}}]},
    {"models": [{"id": "test", "model_name": "internal", "capabilities": {"max_context_tokens": 0}}]},
    {"models": [{"id": "test", "model_name": "internal", "capabilities": {"max_output_tokens": -1}}]},
    {"models": [{"id": "test", "model_name": "internal", "capabilities": {"unknown": True}}]},
    {"provider_options": {}},
    {"runtime_options": {}},
    {"generation": "invalid"},
])
def test_invalid_registration_payload(overrides):
    with pytest.raises(ValidationError):
        WorkerRegistrationRequest.model_validate({**valid_payload(), **overrides})


def test_valid_registration_defaults():
    request = WorkerRegistrationRequest.model_validate(valid_payload())
    assert request.provider == "llama_cpp"
    assert request.max_concurrency == 1
    assert request.lease_ttl_seconds is None
    assert request.models[0].capabilities.streaming is True
    assert request.models[0].capabilities.tool_calling is False


def test_registrar_configuration_contract():
    request = WorkerRegistrationRequest.model_validate({**valid_payload(), "max_concurrency": 32, "lease_ttl_seconds": 60.0})
    config = request.to_registrar_config()
    assert config["worker_id"] == "test-worker"
    assert config["endpoint"] == request.endpoint
    assert config["provider"] == "llama_cpp"
    assert config["max_concurrency"] == 32
    assert config["lease_ttl_seconds"] == 60.0
    assert config["provider_options"] == {"model": "internal-model"}
    assert config["models"] == [request.models[0].model_dump()]
    assert "runtime_options" not in config
    assert "generation" not in config



@pytest.mark.parametrize("capacity", [1, 2048, 4096])
def test_admin_valid_token_capacity(capacity):
    request = WorkerRegistrationRequest.model_validate({
        **valid_payload(),
        "token_capacity": capacity,
    })

    assert request.token_capacity == capacity
    assert request.to_registrar_config()["token_capacity"] == capacity


@pytest.mark.parametrize("overrides", [{}, {"token_capacity": None}])
def test_admin_optional_token_capacity(overrides):
    request = WorkerRegistrationRequest.model_validate({
        **valid_payload(),
        **overrides,
    })

    assert request.token_capacity is None
    assert "token_capacity" not in request.to_registrar_config()


@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, False, 1.5, "2048", [], {}],
)
def test_admin_invalid_token_capacity(capacity):
    with pytest.raises(ValidationError, match="token_capacity"):
        WorkerRegistrationRequest.model_validate({
            **valid_payload(),
            "token_capacity": capacity,
        })
