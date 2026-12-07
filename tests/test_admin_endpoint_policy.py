import json

import pytest

from app.admin.endpoint_policy import (
    EndpointNotAllowed,
    EndpointPolicyUnavailable,
    require_allowed_endpoint,
    validate_endpoint,
)

ENV = "ARCSPOT_ADMIN_ALLOWED_ENDPOINTS"
LOCAL = "http://127.0.0.1:9931/v1"
REMOTE = "https://192.168.1.20:8443/v1"


@pytest.mark.parametrize("endpoint", [LOCAL, REMOTE])
def test_valid_endpoint(endpoint):
    assert validate_endpoint(endpoint) == endpoint


@pytest.mark.parametrize("endpoint", [
    "http://localhost:9931/v1",
    "http://8.8.8.8:9931/v1",
    "http://169.254.1.1:9931/v1",
    "http://0.0.0.0:9931/v1",
    "http://127.0.0.1:0/v1",
    "http://127.0.0.1:65536/v1",
    "http://127.0.0.1:9931/v1?test=1",
    "http://127.0.0.1:9931/v1#test",
    "http://127.0.0.1:9931/v1/",
    "ftp://127.0.0.1:9931/v1",
    "http://127.0.0.1/v1",
    None,
    "",
])
def test_invalid_endpoint(endpoint):
    with pytest.raises(EndpointNotAllowed):
        validate_endpoint(endpoint)


@pytest.mark.parametrize("value", [None, "", "invalid", "[]", "{}", "[null]", "[123]"])
def test_invalid_allowlist(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    with pytest.raises(EndpointPolicyUnavailable):
        require_allowed_endpoint(LOCAL)


def test_explicit_allowlist(monkeypatch):
    monkeypatch.setenv(ENV, json.dumps([LOCAL, REMOTE]))
    assert require_allowed_endpoint(LOCAL) == LOCAL
    assert require_allowed_endpoint(REMOTE) == REMOTE


def test_unlisted_endpoint_is_rejected(monkeypatch):
    monkeypatch.setenv(ENV, json.dumps([LOCAL]))
    with pytest.raises(EndpointNotAllowed):
        require_allowed_endpoint(REMOTE)


def test_invalid_entry_disables_entire_allowlist(monkeypatch):
    monkeypatch.setenv(ENV, json.dumps([LOCAL, "invalid"]))
    with pytest.raises(EndpointPolicyUnavailable):
        require_allowed_endpoint(LOCAL)

