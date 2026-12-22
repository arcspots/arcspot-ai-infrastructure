import pytest
from fastapi.testclient import TestClient

from app.admission import AdmissionRejected
from app.main import app
from app.orchestration import NoAvailableWorker


def request_payload():
    return {
        "model": "arcspot-mock",
        "messages": [
            {"role": "user", "content": "coverage test"}
        ],
        "stream": False,
        "max_tokens": 2,
    }


def test_rate_limit_returns_429_and_retry_after(monkeypatch):
    async def reject_request(client_id):
        return False, 2.4

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.rate_limiter,
            "allow",
            reject_request,
        )

        response = client.post(
            "/v1/chat/completions",
            json=request_payload(),
        )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "3"
    assert response.json()["detail"] == (
        "Rate limit exceeded. Try again later."
    )


def test_admission_rejection_returns_503(monkeypatch):
    async def reject_admission():
        raise AdmissionRejected("internal-sensitive-admission-error")

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            reject_admission,
        )

        response = client.post(
            "/v1/chat/completions",
            json=request_payload(),
        )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["detail"] == "Capacity exhausted"


def test_no_available_worker_releases_admission_lease(monkeypatch):
    class FakeLease:
        def __init__(self):
            self.released = False

        async def release(self):
            self.released = True

    lease = FakeLease()

    async def acquire_lease():
        return lease

    async def no_worker(**kwargs):
        raise NoAvailableWorker("No workers available")

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            acquire_lease,
        )

        monkeypatch.setattr(
            app.state.orchestrator,
            "acquire",
            no_worker,
        )

        response = client.post(
            "/v1/chat/completions",
            json=request_payload(),
        )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert lease.released is True
    assert "No healthy inference worker" in response.json()["detail"]

def test_unexpected_worker_acquisition_error_releases_admission_lease(
    monkeypatch,
):
    class FakeLease:
        def __init__(self):
            self.released = False

        async def release(self):
            self.released = True

    lease = FakeLease()

    async def acquire_lease():
        return lease

    async def fail_worker_acquisition(**kwargs):
        raise RuntimeError("Unexpected worker acquisition failure")

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            acquire_lease,
        )
        monkeypatch.setattr(
            app.state.orchestrator,
            "acquire",
            fail_worker_acquisition,
        )

        with pytest.raises(
            RuntimeError,
            match="Unexpected worker acquisition failure",
        ):
            client.post(
                "/v1/chat/completions",
                json=request_payload(),
            )

    assert lease.released is True

def test_open_circuit_worker_release_failure_releases_admission_lease(
    monkeypatch,
):
    from types import SimpleNamespace

    from app.circuit_breaker import CircuitOpenError, CircuitState

    class FakeAdmissionLease:
        def __init__(self):
            self.released = False

        async def release(self):
            self.released = True

    class FakeWorkerLease:
        def __init__(self):
            self.worker = SimpleNamespace(
                worker_id="failing-release-worker",
                provider=SimpleNamespace(name="mock"),
            )

        async def release(self):
            raise RuntimeError("Worker lease release failed")

    class FakeCircuitBreaker:
        async def acquire(self):
            raise CircuitOpenError(
                retry_after=5.0,
                state=CircuitState.OPEN,
            )

    admission_lease = FakeAdmissionLease()
    worker_lease = FakeWorkerLease()

    async def acquire_admission():
        return admission_lease

    async def acquire_worker(**kwargs):
        return worker_lease

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            acquire_admission,
        )
        monkeypatch.setattr(
            app.state.orchestrator,
            "acquire",
            acquire_worker,
        )
        monkeypatch.setattr(
            app.state.worker_manager,
            "get_worker",
            lambda worker_id: SimpleNamespace(
                circuit_breaker=FakeCircuitBreaker()
            ),
        )

        with pytest.raises(
            RuntimeError,
            match="Worker lease release failed",
        ):
            client.post(
                "/v1/chat/completions",
                json=request_payload(),
            )

    assert admission_lease.released is True

def test_unexpected_runtime_error_releases_both_leases(monkeypatch):
    from types import SimpleNamespace

    class FakeAdmissionLease:
        def __init__(self):
            self.released = False

        async def release(self):
            self.released = True

    class FakeWorkerLease:
        def __init__(self):
            self.worker = SimpleNamespace(
                worker_id="runtime-error-worker",
                token_budget=None,
                provider=SimpleNamespace(name="mock"),
            )
            self.released = False

        async def release(self):
            self.released = True

    admission_lease = FakeAdmissionLease()
    worker_lease = FakeWorkerLease()

    async def acquire_admission():
        return admission_lease

    async def acquire_worker(**kwargs):
        return worker_lease

    def fail_get_worker(worker_id):
        raise RuntimeError("Unexpected runtime lookup failure")

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            acquire_admission,
        )
        monkeypatch.setattr(
            app.state.orchestrator,
            "acquire",
            acquire_worker,
        )
        monkeypatch.setattr(
            app.state.worker_manager,
            "get_worker",
            fail_get_worker,
        )

        with pytest.raises(
            RuntimeError,
            match="Unexpected runtime lookup failure",
        ):
            client.post(
                "/v1/chat/completions",
                json=request_payload(),
            )

    assert worker_lease.released is True
    assert admission_lease.released is True

def test_multiple_open_circuits_use_shortest_retry_after(monkeypatch):
    from types import SimpleNamespace

    from app.circuit_breaker import CircuitOpenError, CircuitState
    from app.orchestration import NoAvailableWorker

    class FakeAdmissionLease:
        async def release(self):
            pass

    class FakeWorkerLease:
        def __init__(self, worker_id):
            self.worker = SimpleNamespace(
                worker_id=worker_id,
                token_budget=None,
                provider=SimpleNamespace(name="mock"),
            )
            self.released = False

        async def release(self):
            self.released = True

    class FakeCircuitBreaker:
        def __init__(self, retry_after):
            self.retry_after = retry_after

        async def acquire(self):
            raise CircuitOpenError(
                retry_after=self.retry_after,
                state=CircuitState.OPEN,
            )

    leases = [
        FakeWorkerLease("worker-slow"),
        FakeWorkerLease("worker-fast"),
    ]

    retry_after_by_worker = {
        "worker-slow": 8.2,
        "worker-fast": 2.1,
    }

    acquisition_count = 0

    async def acquire_admission():
        return FakeAdmissionLease()

    async def acquire_worker(**kwargs):
        nonlocal acquisition_count

        if acquisition_count >= len(leases):
            raise NoAvailableWorker

        lease = leases[acquisition_count]
        acquisition_count += 1
        return lease

    def get_worker(worker_id):
        return SimpleNamespace(
            circuit_breaker=FakeCircuitBreaker(
                retry_after_by_worker[worker_id]
            )
        )

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.admission_controller,
            "acquire",
            acquire_admission,
        )
        monkeypatch.setattr(
            app.state.orchestrator,
            "acquire",
            acquire_worker,
        )
        monkeypatch.setattr(
            app.state.worker_manager,
            "get_worker",
            get_worker,
        )

        response = client.post(
            "/v1/chat/completions",
            json=request_payload(),
        )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "3"
    assert all(lease.released for lease in leases)
