import json

import pytest

from app.worker_config import load_worker_configs


def test_legacy_environment_creates_single_worker():
    config = load_worker_configs({
        "ARCSPOT_PROVIDER": "mock",
        "ARCSPOT_WORKER_ID": "legacy-worker",
        "ARCSPOT_WORKER_MAX_CONCURRENCY": "3",
    })

    assert len(config) == 1
    assert config[0]["worker_id"] == "legacy-worker"
    assert config[0]["provider"] == "mock"
    assert config[0]["max_concurrency"] == 3


def test_json_configuration_creates_multiple_workers():
    raw = json.dumps([
        {
            "worker_id": "worker-a",
            "provider": "llama_cpp",
            "max_concurrency": 2,
            "provider_options": {
                "base_url": "http://127.0.0.1:9931/v1",
                "model": "Qwen2.5-0.5B-Instruct",
            },
        },
        {
            "worker_id": "worker-b",
            "provider": "mock",
            "max_concurrency": 1,
        },
    ])

    config = load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})

    assert len(config) == 2
    assert config[0]["provider_options"]["base_url"].endswith("/v1")
    assert config[1]["worker_id"] == "worker-b"


def test_json_configuration_rejects_invalid_json():
    with pytest.raises(ValueError, match="JSON invalido"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": "[invalid"})


def test_json_configuration_rejects_empty_pool():
    with pytest.raises(ValueError, match="lista nao vazia"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": "[]"})


def test_json_configuration_rejects_duplicate_worker_ids():
    raw = json.dumps([
        {"worker_id": "same", "provider": "mock"},
        {"worker_id": "same", "provider": "mock"},
    ])

    with pytest.raises(ValueError, match="duplicado"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})


def test_json_configuration_rejects_unknown_provider():
    raw = json.dumps([
        {"worker_id": "worker-a", "provider": "unknown"},
    ])

    with pytest.raises(ValueError, match="provider invalido"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})


def test_json_configuration_rejects_invalid_capacity():
    raw = json.dumps([
        {
            "worker_id": "worker-a",
            "provider": "mock",
            "max_concurrency": 0,
        },
    ])

    with pytest.raises(ValueError, match="inteiro >= 1"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})


def test_json_configuration_rejects_provider_option_for_wrong_engine():
    raw = json.dumps([
        {
            "worker_id": "worker-a",
            "provider": "mock",
            "provider_options": {"base_url": "http://localhost"},
        },
    ])

    with pytest.raises(ValueError, match="invalidas para mock"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})


def test_json_configuration_accepts_runtime_options():
    raw = json.dumps([
        {
            "worker_id": "worker-a",
            "provider": "mock",
            "runtime_options": {
                "health_interval_seconds": 5,
                "circuit_failure_threshold": 2,
            },
        },
    ])

    config = load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})

    assert config[0]["runtime_options"]["health_interval_seconds"] == 5

# ---------------------------------------------------------------------
# Cobertura adicional: validacao de configuracoes e caminhos legados
# ---------------------------------------------------------------------

def load_json_worker(worker):
    return load_worker_configs({
        "ARCSPOT_WORKERS_JSON": json.dumps([worker])
    })


@pytest.mark.parametrize(
    "raw",
    [
        '{"worker_id":"worker-a","provider":"mock"}',
        'null',
        '"worker"',
        '123',
    ],
)
def test_json_configuration_rejects_non_list_root(raw):
    with pytest.raises(ValueError, match="lista nao vazia"):
        load_worker_configs({"ARCSPOT_WORKERS_JSON": raw})


def test_json_configuration_rejects_non_object_worker():
    with pytest.raises(ValueError, match="objeto JSON"):
        load_worker_configs({
            "ARCSPOT_WORKERS_JSON": json.dumps([None])
        })


def test_json_configuration_rejects_unknown_worker_fields():
    with pytest.raises(ValueError, match="campos desconhecidos"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            "unexpected": True,
        })


@pytest.mark.parametrize("worker_id", ["", " ", "\t", None, 123])
def test_json_configuration_rejects_invalid_worker_id(worker_id):
    with pytest.raises(ValueError, match="worker_id"):
        load_json_worker({
            "worker_id": worker_id,
            "provider": "mock",
        })


@pytest.mark.parametrize("provider", ["", "MOCK", "unknown", None, 123])
def test_json_configuration_rejects_invalid_provider(provider):
    with pytest.raises(ValueError, match="provider invalido"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": provider,
        })


@pytest.mark.parametrize("capacity", [True, False, 1.5, 0, -1, "2"])
def test_json_configuration_rejects_invalid_concurrency_types_and_values(
    capacity,
):
    with pytest.raises(ValueError, match="inteiro >= 1"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            "max_concurrency": capacity,
        })


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider_options", None),
        ("provider_options", []),
        ("provider_options", "invalid"),
        ("runtime_options", None),
        ("runtime_options", []),
        ("runtime_options", "invalid"),
    ],
)
def test_json_configuration_rejects_non_object_options(field, value):
    with pytest.raises(ValueError, match="precisa ser um objeto"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            field: value,
        })


def test_json_configuration_rejects_unknown_runtime_option():
    with pytest.raises(ValueError, match="runtime_options desconhecidas"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            "runtime_options": {"unknown_option": 10},
        })


@pytest.mark.parametrize(
    "field,value",
    [
        ("health_failure_threshold", True),
        ("health_failure_threshold", 1.5),
        ("health_failure_threshold", 0),
        ("health_failure_threshold", -1),
        ("circuit_failure_threshold", True),
        ("circuit_failure_threshold", 1.5),
        ("circuit_failure_threshold", 0),
        ("circuit_failure_threshold", -1),
    ],
)
def test_json_configuration_rejects_invalid_integer_runtime_thresholds(
    field,
    value,
):
    with pytest.raises(ValueError, match="inteiro >= 1"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            "runtime_options": {field: value},
        })


@pytest.mark.parametrize(
    "field,value",
    [
        ("health_interval_seconds", True),
        ("health_interval_seconds", "5"),
        ("health_interval_seconds", 0),
        ("health_interval_seconds", -1),
        ("health_timeout_seconds", False),
        ("health_timeout_seconds", "3"),
        ("health_timeout_seconds", 0),
        ("health_timeout_seconds", -1),
        ("degraded_latency_seconds", True),
        ("degraded_latency_seconds", "1.5"),
        ("degraded_latency_seconds", 0),
        ("degraded_latency_seconds", -1),
        ("circuit_recovery_seconds", False),
        ("circuit_recovery_seconds", "10"),
        ("circuit_recovery_seconds", 0),
        ("circuit_recovery_seconds", -1),
    ],
)
def test_json_configuration_rejects_invalid_positive_runtime_values(
    field,
    value,
):
    with pytest.raises(ValueError, match="precisa ser"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "mock",
            "runtime_options": {field: value},
        })


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_url", ""),
        ("base_url", " "),
        ("base_url", None),
        ("base_url", 123),
        ("model", ""),
        ("model", " "),
        ("model", None),
        ("model", 123),
    ],
)
def test_json_configuration_rejects_invalid_llama_string_options(
    field,
    value,
):
    with pytest.raises(ValueError, match="provider_options"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "llama_cpp",
            "provider_options": {field: value},
        })


@pytest.mark.parametrize("timeout", [True, False, "10", 0, -1])
def test_json_configuration_rejects_invalid_llama_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "llama_cpp",
            "provider_options": {"timeout": timeout},
        })


@pytest.mark.parametrize(
    "value",
    ["true", 1, 0, None, [], {}],
)
def test_json_configuration_rejects_non_boolean_stream_usage(value):
    with pytest.raises(ValueError, match="precisa ser booleano"):
        load_json_worker({
            "worker_id": "worker-a",
            "provider": "llama_cpp",
            "provider_options": {"stream_include_usage": value},
        })


def test_json_configuration_accepts_all_llama_options():
    config = load_json_worker({
        "worker_id": "llama-worker",
        "provider": "llama_cpp",
        "max_concurrency": 2,
        "provider_options": {
            "base_url": "http://127.0.0.1:9931/v1",
            "model": "Qwen2.5-0.5B-Instruct",
            "timeout": 30,
            "stream_include_usage": True,
        },
        "runtime_options": {
            "health_interval_seconds": 5,
            "health_timeout_seconds": 3,
            "health_failure_threshold": 3,
            "degraded_latency_seconds": 1.5,
            "circuit_failure_threshold": 4,
            "circuit_recovery_seconds": 10,
        },
    })

    assert config[0]["worker_id"] == "llama-worker"
    assert config[0]["provider"] == "llama_cpp"
    assert config[0]["max_concurrency"] == 2
    assert config[0]["provider_options"]["stream_include_usage"] is True
    assert config[0]["runtime_options"]["circuit_recovery_seconds"] == 10


def test_legacy_environment_uses_default_values():
    config = load_worker_configs({})

    assert config == [{
        "worker_id": "llama_cpp-local",
        "provider": "mock",
        "max_concurrency": 2,
        "provider_options": {},
        "runtime_options": {},
    }]


def test_legacy_environment_normalizes_provider_and_worker_id():
    config = load_worker_configs({
        "ARCSPOT_PROVIDER": " MOCK ",
        "ARCSPOT_WORKER_ID": "  legacy-worker  ",
        "ARCSPOT_MAX_CONCURRENCY": "4",
    })

    assert config[0]["worker_id"] == "legacy-worker"
    assert config[0]["provider"] == "mock"
    assert config[0]["max_concurrency"] == 4


def test_legacy_environment_prefers_worker_specific_concurrency():
    config = load_worker_configs({
        "ARCSPOT_WORKER_MAX_CONCURRENCY": "5",
        "ARCSPOT_MAX_CONCURRENCY": "2",
    })

    assert config[0]["max_concurrency"] == 5


def test_legacy_environment_rejects_invalid_concurrency_conversion():
    with pytest.raises(ValueError):
        load_worker_configs({
            "ARCSPOT_WORKER_MAX_CONCURRENCY": "invalid"
        })


def test_json_configuration_returns_independent_option_dictionaries():
    config = load_json_worker({
        "worker_id": "worker-a",
        "provider": "llama_cpp",
        "provider_options": {"model": "model-a"},
        "runtime_options": {"health_interval_seconds": 5},
    })

    config[0]["provider_options"]["model"] = "changed"
    config[0]["runtime_options"]["health_interval_seconds"] = 99

    assert config[0]["provider_options"]["model"] == "changed"
    assert config[0]["runtime_options"]["health_interval_seconds"] == 99
