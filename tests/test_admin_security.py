import httpx
import pytest

from fastapi import Depends, FastAPI

from app.admin.security import require_admin


TEST_TOKEN = "arcspot-test-token-" + "a" * 48


@pytest.fixture
def admin_app():
    app = FastAPI()

    @app.get(
        "/admin/probe",
        dependencies=[Depends(require_admin)],
    )
    async def admin_probe():
        return {"status": "authorized"}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured_token,authorization,expected_status",
    [
        (None, None, 503),
        ("", None, 503),
        ("short-token", None, 503),
        ("a" * 32 + " ", None, 503),
        (TEST_TOKEN, None, 401),
        (TEST_TOKEN, "Bearer invalid-token", 401),
        (TEST_TOKEN, "Basic invalid-token", 401),
        (TEST_TOKEN, "Bearer", 401),
        (TEST_TOKEN, "Bearer " + TEST_TOKEN, 200),
        (TEST_TOKEN, "bearer " + TEST_TOKEN, 200),
    ],
)
async def test_admin_authentication(
    monkeypatch,
    admin_app,
    configured_token,
    authorization,
    expected_status,
):
    if configured_token is None:
        monkeypatch.delenv(
            "ARCSPOT_ADMIN_TOKEN",
            raising=False,
        )
    else:
        monkeypatch.setenv(
            "ARCSPOT_ADMIN_TOKEN",
            configured_token,
        )

    headers = {}

    if authorization is not None:
        headers["Authorization"] = authorization

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=admin_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/admin/probe",
            headers=headers,
        )

    assert response.status_code == expected_status

    if expected_status == 401:
        assert response.headers["WWW-Authenticate"] == "Bearer"

    if expected_status == 200:
        assert response.json() == {"status": "authorized"}

    assert TEST_TOKEN not in response.text


@pytest.mark.asyncio
async def test_public_endpoint_remains_accessible(
    monkeypatch,
    admin_app,
):
    monkeypatch.delenv(
        "ARCSPOT_ADMIN_TOKEN",
        raising=False,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=admin_app),
        base_url="http://test",
    ) as client:
        health = await client.get("/health")
        admin = await client.get("/admin/probe")

    assert health.status_code == 200
    assert admin.status_code == 503


@pytest.mark.asyncio
async def test_admin_token_rotation(monkeypatch, admin_app):
    old_token = TEST_TOKEN
    new_token = "arcspot-rotated-token-" + "b" * 48

    monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", old_token)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=admin_app),
        base_url="http://test",
    ) as client:

        response = await client.get(
            "/admin/probe",
            headers={"Authorization": f"Bearer {old_token}"},
        )

        assert response.status_code == 200

        monkeypatch.setenv("ARCSPOT_ADMIN_TOKEN", new_token)

        response = await client.get(
            "/admin/probe",
            headers={"Authorization": f"Bearer {old_token}"},
        )

        assert response.status_code == 401

        response = await client.get(
            "/admin/probe",
            headers={"Authorization": f"Bearer {new_token}"},
        )

        assert response.status_code == 200