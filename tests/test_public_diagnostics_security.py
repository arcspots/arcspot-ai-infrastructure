import pytest
from httpx import ASGITransport, AsyncClient
from app.main import app

TOKEN = "arcspot-diagnostics-test-token-0123456789"

@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/workers/health", "/workers/performance"])
async def test_diagnostics_require_admin_token(monkeypatch, path):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", TOKEN)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            anonymous = await client.get(path)
            invalid = await client.get(path, headers={"Authorization": "Bearer invalid"})
            authorized = await client.get(path, headers={"Authorization": f"Bearer {TOKEN}"})
    assert anonymous.status_code == 401
    assert invalid.status_code == 401
    assert authorized.status_code == 200

@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/workers/health", "/workers/performance"])
async def test_diagnostics_disabled_without_configured_token(monkeypatch, path):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")
    monkeypatch.delenv("ARCSPOT_ADMIN_TOKEN", raising=False)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get(path)
    assert response.status_code == 503

