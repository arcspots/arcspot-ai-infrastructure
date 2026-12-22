import pytest

from app.main import app


@pytest.mark.parametrize("method,path,code,model,responses", [
    ("get", "/admin/workers", "200", "WorkerListResponse", {"200", "401", "503"}),
    ("get", "/admin/workers/{worker_id}", "200", "WorkerResponse", {"200", "401", "404", "422", "503"}),
    ("get", "/admin/deployments", "200", "DeploymentListResponse", {"200", "401", "503"}),
    ("post", "/admin/workers", "201", "WorkerRegistrationResponse", {"201", "401", "403", "409", "422", "503"}),
    ("post", "/admin/workers/{worker_id}/heartbeat", "200", "WorkerHeartbeatResponse", {"200", "401", "404", "409", "422", "503"}),
    ("delete", "/admin/workers/{worker_id}", "202", "WorkerRemovalResponse", {"202", "401", "404", "409", "422", "503"}),
])
def test_admin_openapi_contract(method, path, code, model, responses):
    operation = app.openapi()["paths"][path][method]
    assert operation["security"] == [{"ArcspotAdminBearer": []}]
    assert set(operation["responses"]) == responses
    schema = operation["responses"][code]["content"]["application/json"]["schema"]
    assert schema["$ref"] == "#/components/schemas/" + model

