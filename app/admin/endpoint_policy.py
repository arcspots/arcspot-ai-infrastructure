"""Fail-closed endpoint policy for dynamic worker registration."""

import ipaddress
import json
import os
import re

ALLOWLIST_ENV = "ARCSPOT_ADMIN_ALLOWED_ENDPOINTS"

ENDPOINT_PATTERN = re.compile(r"(https?)://([0-9.]+):([0-9]{1,5})/v1", re.ASCII)

PRIVATE_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)


class EndpointPolicyError(ValueError):
    pass


class EndpointPolicyUnavailable(EndpointPolicyError):
    pass


class EndpointNotAllowed(EndpointPolicyError):
    pass


def validate_endpoint(endpoint: str) -> str:
    if not isinstance(endpoint, str):
        raise EndpointNotAllowed("Invalid worker endpoint.")

    match = ENDPOINT_PATTERN.fullmatch(endpoint)
    if match is None:
        raise EndpointNotAllowed("Invalid worker endpoint.")

    scheme, host, port_text = match.groups()

    try:
        address = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError:
        raise EndpointNotAllowed("Invalid worker endpoint.") from None

    port = int(port_text)
    if not 1 <= port <= 65535:
        raise EndpointNotAllowed("Invalid worker endpoint port.")

    permitted = address == ipaddress.IPv4Address("127.0.0.1") or any(address in network for network in PRIVATE_NETWORKS)

    if not permitted:
        raise EndpointNotAllowed("Worker network is not permitted.")

    canonical = f"{scheme}://{address}:{port}/v1"
    if endpoint != canonical:
        raise EndpointNotAllowed("Non-canonical worker endpoint.")

    return canonical


def load_allowed_endpoints() -> frozenset[str]:
    raw = os.getenv(ALLOWLIST_ENV, "")
    if not raw:
        raise EndpointPolicyUnavailable("Worker endpoint allowlist is not configured.")

    try:
        values = json.loads(raw)
    except (ValueError, RecursionError):
        raise EndpointPolicyUnavailable("Invalid worker endpoint allowlist.") from None

    if not isinstance(values, list) or not values:
        raise EndpointPolicyUnavailable("Invalid worker endpoint allowlist.")

    try:
        return frozenset(validate_endpoint(value) for value in values)
    except EndpointPolicyError:
        raise EndpointPolicyUnavailable("Invalid worker endpoint allowlist.") from None


def require_allowed_endpoint(endpoint: str) -> str:
    allowed = load_allowed_endpoints()
    canonical = validate_endpoint(endpoint)

    if canonical not in allowed:
        raise EndpointNotAllowed("Worker endpoint is not authorized.")

    return canonical

