"""Strict request schemas for the administrative control plane."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


WORKER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"


class AdminModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class WorkerCapabilitiesRequest(AdminModel):
    streaming: bool = True
    tool_calling: bool = False

    max_context_tokens: int | None = Field(
        default=None,
        ge=1,
    )

    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
    )


class WorkerModelRequest(AdminModel):
    id: str = Field(min_length=1, max_length=128)
    model_name: str = Field(min_length=1, max_length=256)

    capabilities: WorkerCapabilitiesRequest = Field(
        default_factory=WorkerCapabilitiesRequest,
    )


class WorkerRegistrationRequest(AdminModel):
    worker_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=WORKER_ID_PATTERN,
    )

    provider: Literal["llama_cpp"] = "llama_cpp"

    endpoint: str = Field(
        min_length=1,
        max_length=2048,
    )

    max_concurrency: int = Field(
        default=1,
        ge=1,
        le=32,
    )

    token_capacity: int | None = Field(
        default=None,
        ge=1,
    )

    lease_ttl_seconds: float | None = Field(
        default=None,
        ge=5,
        le=3600,
        allow_inf_nan=False,
    )

    # "gateway" renews the lease internally until the worker is removed.
    # "worker" lets it expire unless the worker sends HTTP heartbeats.
    lease_renewal: Literal["gateway", "worker"] = "gateway"

    models: list[WorkerModelRequest] = Field(
        min_length=1,
        max_length=1,
    )

    def to_registrar_config(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "provider": self.provider,
            "endpoint": self.endpoint,
            "max_concurrency": self.max_concurrency,
            **(
                {"token_capacity": self.token_capacity}
                if self.token_capacity is not None
                else {}
            ),
            "lease_ttl_seconds": self.lease_ttl_seconds,
            "lease_renewal": self.lease_renewal,
            "provider_options": {
                "model": self.models[0].model_name,
            },
            "models": [
                model.model_dump()
                for model in self.models
            ],
        }


class WorkerHeartbeatRequest(AdminModel):
    # ASCII only: generations are compared with secrets.compare_digest.
    generation: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class AdminResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)


class WorkerResponse(AdminResponse):
    worker_id: str
    provider: str
    health_status: str
    active_requests: int
    max_concurrency: int
    utilization: float

    token_capacity: int | None = Field(default=None, ge=1)
    reserved_tokens: int | None = Field(default=None, ge=0)
    available_tokens: int | None = Field(default=None, ge=0)
    token_utilization: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class WorkerListResponse(AdminResponse):
    object: Literal["list"]
    count: int
    data: list[WorkerResponse]


class DeploymentCapabilitiesResponse(AdminResponse):
    streaming: bool
    tool_calling: bool
    max_context_tokens: int | None
    max_output_tokens: int | None


class DeploymentResponse(AdminResponse):
    model_id: str
    worker_id: str
    model_name: str
    capabilities: DeploymentCapabilitiesResponse


class DeploymentListResponse(AdminResponse):
    object: Literal["list"]
    count: int
    data: list[DeploymentResponse]


class WorkerRegistrationResponse(AdminResponse):
    worker_id: str
    state: Literal["ACTIVE"]
    endpoint: str
    deployments: list[DeploymentResponse]

    # Only sent when the worker renews its own lease.
    generation: str | None = None
    lease_ttl_seconds: float | None = None
    lease_renewal: Literal["worker"] | None = None


class WorkerHeartbeatResponse(AdminResponse):
    worker_id: str
    lease_ttl_seconds: float
    expires_in_seconds: float


class WorkerRemovalResponse(AdminResponse):
    worker_id: str
    state: Literal["DRAINING"]

