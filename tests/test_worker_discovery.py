import asyncio

import pytest

from app.worker_discovery import (
    WorkerAlreadyRegistered,
    WorkerDiscovery,
    WorkerGenerationMismatch,
    WorkerLeaseExpired,
    WorkerNotRegistered,
)


class FakeClock:
    def __init__(self, initial=100.0):
        self.current = initial

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


def test_register_creates_unique_generation_and_snapshot():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=30,
            clock=clock,
        )

        result = await discovery.register(
            worker_id="remote-a",
            provider="llama_cpp",
            endpoint="http://127.0.0.1:9931/v1",
            max_concurrency=4,
        )

        assert result["worker_id"] == "remote-a"
        assert result["provider"] == "llama_cpp"
        assert result["endpoint"] == "http://127.0.0.1:9931/v1"
        assert result["max_concurrency"] == 4
        assert result["expires_in_seconds"] == 30
        assert result["expired"] is False
        assert len(result["generation"]) >= 32

    asyncio.run(scenario())


def test_duplicate_registration_is_rejected_even_after_expiration():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=5,
            clock=clock,
        )

        await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )

        clock.advance(6)

        with pytest.raises(WorkerAlreadyRegistered):
            await discovery.register(
                "remote-a", "llama_cpp",
                "http://localhost:9932/v1", 2,
            )

    asyncio.run(scenario())


def test_heartbeat_renews_lease():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=10,
            clock=clock,
        )

        registered = await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )

        clock.advance(4)

        renewed = await discovery.heartbeat(
            "remote-a",
            registered["generation"],
        )

        assert renewed["expires_in_seconds"] == 10
        assert renewed["last_heartbeat_age_seconds"] == 0

        clock.advance(3)

        current = await discovery.get("remote-a")
        assert current["expires_in_seconds"] == 7

    asyncio.run(scenario())


def test_expired_lease_cannot_be_renewed():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=5,
            clock=clock,
        )

        registered = await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )

        clock.advance(5)

        with pytest.raises(WorkerLeaseExpired):
            await discovery.heartbeat(
                "remote-a",
                registered["generation"],
            )

    asyncio.run(scenario())


def test_old_generation_cannot_renew_or_remove_registration():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(clock=clock)

        first = await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )

        with pytest.raises(WorkerGenerationMismatch):
            await discovery.heartbeat(
                "remote-a",
                "stale-generation",
            )

        with pytest.raises(WorkerGenerationMismatch):
            await discovery.unregister(
                "remote-a",
                "stale-generation",
            )

        current = await discovery.get("remote-a")
        assert current["generation"] == first["generation"]

    asyncio.run(scenario())


def test_expired_workers_are_detected_without_automatic_removal():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=5,
            clock=clock,
        )

        await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )
        await discovery.register(
            "remote-b", "llama_cpp",
            "http://localhost:9932/v1", 2,
        )

        clock.advance(6)

        expired = await discovery.list_expired()
        assert [item["worker_id"] for item in expired] == [
            "remote-a", "remote-b"
        ]
        assert all(item["expired"] for item in expired)

        # Discovery does not remove or close workers on its own.
        registrations = await discovery.list_registrations()
        assert len(registrations) == 2

    asyncio.run(scenario())


def test_unregister_requires_current_generation():
    async def scenario():
        discovery = WorkerDiscovery()

        registered = await discovery.register(
            "remote-a", "llama_cpp",
            "http://localhost:9931/v1", 2,
        )

        removed = await discovery.unregister(
            "remote-a",
            registered["generation"],
        )

        assert removed["worker_id"] == "remote-a"

        with pytest.raises(WorkerNotRegistered):
            await discovery.get("remote-a")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "localhost:9931/v1",
        "ftp://localhost/model",
        "http://user:pass@localhost:9931/v1",
        "http://localhost:9931/v1?token=secret",
    ],
)
def test_invalid_endpoint_is_rejected(endpoint):
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a", "llama_cpp", endpoint, 2
            )

    asyncio.run(scenario())


def test_invalid_registration_fields_are_rejected():
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.register(
                " ", "llama_cpp",
                "http://localhost:9931/v1", 2,
            )

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a", "unknown",
                "http://localhost:9931/v1", 2,
            )

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a", "llama_cpp",
                "http://localhost:9931/v1", 0,
            )

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a", "llama_cpp",
                "http://localhost:9931/v1", 2,
                lease_ttl_seconds=0,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "ttl",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**10000,
        True,
        0,
        -1,
    ],
    ids=["nan", "positive-inf", "negative-inf", "oversized-int", "boolean", "zero", "negative"],
)
def test_invalid_lease_ttl_values_are_rejected(ttl):
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a",
                "llama_cpp",
                "http://localhost:9931/v1",
                2,
                lease_ttl_seconds=ttl,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "ttl",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**10000,
        True,
        0,
        -1,
    ],
    ids=["nan", "positive-inf", "negative-inf", "oversized-int", "boolean", "zero", "negative"],
)
def test_invalid_default_lease_ttl_values_are_rejected(ttl):
    with pytest.raises(ValueError):
        WorkerDiscovery(default_lease_ttl_seconds=ttl)


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:invalid/v1",
        "http://localhost:65536/v1",
        "http://localhost:0/v1",
        "http://[invalid-ipv6/v1",
        "http://bad host:9931/v1",
        "http://@localhost:9931/v1",
    ],
)
def test_malformed_endpoint_authority_is_rejected(endpoint):
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a", "llama_cpp", endpoint, 2
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "provider",
    [
        None,
        123,
        [],
        {},
    ],
)
def test_provider_must_be_a_supported_string(provider):
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a",
                provider,
                "http://localhost:9931/v1",
                2,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "generation",
    [
        None,
        123,
        [],
        {},
        "",
    ],
)
def test_heartbeat_rejects_invalid_generation_types(generation):
    async def scenario():
        discovery = WorkerDiscovery()

        await discovery.register(
            "remote-a",
            "llama_cpp",
            "http://localhost:9931/v1",
            2,
        )

        with pytest.raises(ValueError):
            await discovery.heartbeat("remote-a", generation)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "generation",
    [
        None,
        123,
        [],
        {},
        "",
    ],
)
def test_unregister_rejects_invalid_generation_types(generation):
    async def scenario():
        discovery = WorkerDiscovery()

        await discovery.register(
            "remote-a",
            "llama_cpp",
            "http://localhost:9931/v1",
            2,
        )

        with pytest.raises(ValueError):
            await discovery.unregister("remote-a", generation)

    asyncio.run(scenario())


def test_clock_must_be_callable():
    with pytest.raises(ValueError):
        WorkerDiscovery(clock=None)


@pytest.mark.parametrize(
    "worker_id",
    [
        None,
        123,
        [],
        {},
        "",
        "   ",
    ],
)
def test_heartbeat_rejects_invalid_worker_id(worker_id):
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(ValueError):
            await discovery.heartbeat(worker_id, "generation")

    asyncio.run(scenario())

@pytest.mark.parametrize(
    "clock_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "100",
        True,
        10**10000,
    ],
    ids=[
        "nan",
        "positive-inf",
        "negative-inf",
        "none",
        "string",
        "bool",
        "oversized-int",
    ],
)
def test_register_rejects_invalid_clock_values(clock_value):
    discovery = WorkerDiscovery(clock=lambda: clock_value)

    async def scenario():
        with pytest.raises(ValueError):
            await discovery.register(
                "remote-a",
                "llama_cpp",
                "http://localhost:9931/v1",
                2,
            )

        assert "remote-a" not in discovery._registrations

    asyncio.run(scenario())


def test_unregister_preserves_registration_when_clock_is_invalid():
    async def scenario():
        clock = FakeClock()
        discovery = WorkerDiscovery(clock=clock)

        registered = await discovery.register(
            "remote-a",
            "llama_cpp",
            "http://localhost:9931/v1",
            2,
        )

        clock.current = float("nan")

        with pytest.raises(ValueError):
            await discovery.unregister(
                "remote-a",
                registered["generation"],
            )

        clock.current = 100.0

        current = await discovery.get("remote-a")
        assert current["worker_id"] == "remote-a"
        assert current["generation"] == registered["generation"]

    asyncio.run(scenario())

def test_heartbeat_rejects_unregistered_worker():
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(WorkerNotRegistered):
            await discovery.heartbeat("missing-worker", "generation")

    asyncio.run(scenario())


def test_unregister_rejects_unregistered_worker():
    async def scenario():
        discovery = WorkerDiscovery()

        with pytest.raises(WorkerNotRegistered):
            await discovery.unregister("missing-worker", "generation")

    asyncio.run(scenario())

def test_register_rejects_overflowing_expiration():
    async def scenario():
        clock = FakeClock(initial=1e308)
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=1e308,
            clock=clock,
        )

        with pytest.raises(ValueError, match="expires_at"):
            await discovery.register(
                "remote-a",
                "llama_cpp",
                "http://localhost:9931/v1",
                2,
            )

        assert "remote-a" not in discovery._registrations

    asyncio.run(scenario())


def test_heartbeat_preserves_registration_when_expiration_overflows():
    async def scenario():
        clock = FakeClock(initial=0.0)
        discovery = WorkerDiscovery(
            default_lease_ttl_seconds=1e308,
            clock=clock,
        )

        registered = await discovery.register(
            "remote-a",
            "llama_cpp",
            "http://localhost:9931/v1",
            2,
        )
        original = discovery._registrations["remote-a"]

        clock.current = 9e307

        with pytest.raises(ValueError, match="expires_at"):
            await discovery.heartbeat(
                "remote-a",
                registered["generation"],
            )

        assert discovery._registrations["remote-a"] is original
        assert original.expires_at == 1e308
        assert original.last_heartbeat_at == 0.0

    asyncio.run(scenario())
