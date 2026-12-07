import json

import pytest

from app.worker_config import load_worker_configs


def load_json_worker(**options):
    worker = {
        "worker_id": "token-capacity-test",
        "provider": "mock",
        **options,
    }

    return load_worker_configs({
        "ARCSPOT_WORKERS_JSON": json.dumps([worker]),
    })[0]


def test_optional_capacity_preserves_legacy_shape():
    worker = load_json_worker()

    assert "token_capacity" not in worker


def test_explicit_null_capacity():
    worker = load_json_worker(token_capacity=None)

    assert "token_capacity" not in worker


@pytest.mark.parametrize("capacity", [1, 2048, 4096, 32768])
def test_valid_json_capacity(capacity):
    worker = load_json_worker(token_capacity=capacity)

    assert worker["token_capacity"] == capacity


@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, False, 1.5, "2048", [], {}],
)
def test_invalid_json_capacity(capacity):
    with pytest.raises(ValueError, match="token_capacity"):
        load_json_worker(token_capacity=capacity)


def test_legacy_environment_capacity():
    worker = load_worker_configs({
        "ARCSPOT_PROVIDER": "mock",
        "ARCSPOT_WORKER_TOKEN_CAPACITY": "2048",
    })[0]

    assert worker["token_capacity"] == 2048


def test_legacy_environment_without_capacity():
    worker = load_worker_configs({
        "ARCSPOT_PROVIDER": "mock",
    })[0]

    assert "token_capacity" not in worker


@pytest.mark.parametrize(
    "capacity",
    ["0", "-1", "true", "1.5", "", "abc", "   "],
)
def test_invalid_environment_capacity(capacity):
    with pytest.raises(
        ValueError,
        match="ARCSPOT_WORKER_TOKEN_CAPACITY",
    ):
        load_worker_configs({
            "ARCSPOT_PROVIDER": "mock",
            "ARCSPOT_WORKER_TOKEN_CAPACITY": capacity,
        })


def test_independent_worker_capacities():
    workers = load_worker_configs({
        "ARCSPOT_WORKERS_JSON": json.dumps([
            {
                "worker_id": "worker-a",
                "provider": "mock",
                "token_capacity": 2048,
            },
            {
                "worker_id": "worker-b",
                "provider": "mock",
                "token_capacity": 4096,
            },
        ]),
    })

    assert workers[0]["token_capacity"] == 2048
    assert workers[1]["token_capacity"] == 4096


def test_json_configuration_takes_precedence():
    workers = load_worker_configs({
        "ARCSPOT_WORKER_TOKEN_CAPACITY": "9999",
        "ARCSPOT_WORKERS_JSON": json.dumps([
            {
                "worker_id": "worker-a",
                "provider": "mock",
                "token_capacity": 2048,
            },
        ]),
    })

    assert workers[0]["token_capacity"] == 2048
