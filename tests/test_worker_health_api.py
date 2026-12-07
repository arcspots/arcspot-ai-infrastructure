import httpx
import pytest

from app.main import app

DIAGNOSTICS_HEADERS = {"Authorization": "Bearer arcspot-diagnostics-test-token-0123456789"}

@pytest.fixture(autouse=True)
def configure_diagnostics_auth(monkeypatch):
    monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", "arcspot-diagnostics-test-token-0123456789")




@pytest.mark.asyncio
async def test_workers_health_endpoint_reports_mock_provider(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async with app.router.lifespan_context(app):
        monitor = app.state.worker_health_monitor
        await monitor.check_once()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/workers/health", headers=DIAGNOSTICS_HEADERS)

        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "ok"
        assert len(data["workers"]) == 1
        assert data["workers"][0]["provider"] == "mock"
        assert data["workers"][0]["status"] == "HEALTHY"

    assert monitor._task is None


@pytest.mark.asyncio
async def test_workers_health_endpoint_reports_unhealthy_worker(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_WORKER_HEALTH_FAILURE_THRESHOLD", "1")

    async with app.router.lifespan_context(app):
        monitor = app.state.worker_health_monitor

        async def failing_health_check():
            raise RuntimeError("simulated worker failure")

        app.state.provider.health_check = failing_health_check
        await monitor.check_once()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/workers/health", headers=DIAGNOSTICS_HEADERS)

        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["workers"][0]["status"] == "UNHEALTHY"
        assert data["workers"][0]["last_error"] == "Health check failed."
        assert "simulated worker failure" not in response.text
        assert "simulated worker failure" in monitor.snapshot()["last_error"]

    assert monitor._task is None


@pytest.mark.asyncio
async def test_gateway_liveness_remains_independent_of_worker_health(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["service"] == "arcspot-inference-gateway"


@pytest.mark.asyncio
async def test_workers_health_endpoint_hides_provider_details(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    async with app.router.lifespan_context(app):
        monitor = app.state.worker_health_monitor

        async def sensitive_health_check():
            return {"internal_metadata": "synthetic-sensitive-value"}

        monkeypatch.setattr(app.state.provider, "health_check", sensitive_health_check)
        await monitor.check_once()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/workers/health", headers=DIAGNOSTICS_HEADERS)

        assert response.status_code == 200
        worker = response.json()["workers"][0]
        assert worker["status"] == "HEALTHY"
        assert worker["details"] is None
        assert worker["last_error"] is None
        assert "synthetic-sensitive-value" not in response.text
        assert monitor.snapshot()["details"]["internal_metadata"] == "synthetic-sensitive-value"

