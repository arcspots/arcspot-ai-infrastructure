from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app.model_registry import (
    ModelCapabilities,
    ModelDeployment,
    ModelRegistry,
    UnknownModelError,
)


def deployment(
    worker_id: str,
    model_id: str = "arcspot-chat",
    model_name: str = "qwen2.5:0.5b",
    capabilities: ModelCapabilities | None = None,
) -> ModelDeployment:
    return ModelDeployment(
        model_id=model_id,
        worker_id=worker_id,
        model_name=model_name,
        capabilities=capabilities or ModelCapabilities(),
    )


def test_registry_registers_and_resolves_model():
    registry = ModelRegistry()
    item = deployment("worker-a")

    registry.register_deployment(item)

    assert registry.resolve("arcspot-chat") == (item,)
    assert registry.list_models() == ("arcspot-chat",)
    assert registry.list_deployments() == (item,)


def test_multiple_workers_can_serve_same_public_model():
    registry = ModelRegistry()

    first = deployment(
        "worker-a",
        model_name="qwen2.5:0.5b",
    )
    second = deployment(
        "worker-b",
        model_name="llama3.2",
    )

    registry.register_deployment(first)
    registry.register_deployment(second)

    resolved = registry.resolve("arcspot-chat")

    assert resolved == (first, second)
    assert registry.eligible_worker_ids("arcspot-chat") == (
        "worker-a",
        "worker-b",
    )


def test_worker_can_serve_multiple_public_models():
    registry = ModelRegistry()

    first = deployment("worker-a", model_id="arcspot-chat")
    second = deployment(
        "worker-a",
        model_id="arcspot-code",
        model_name="qwen-coder",
    )

    registry.register_deployment(first)
    registry.register_deployment(second)

    assert registry.list_models() == (
        "arcspot-chat",
        "arcspot-code",
    )
    assert len(registry.list_deployments()) == 2


def test_registry_rejects_duplicate_model_per_worker():
    registry = ModelRegistry()

    registry.register_deployment(deployment("worker-a"))

    with pytest.raises(ValueError, match="já oferece"):
        registry.register_deployment(deployment("worker-a"))


def test_registry_rejects_invalid_deployment():
    with pytest.raises(ValueError, match="worker_id"):
        ModelDeployment(
            model_id="arcspot-chat",
            worker_id=" ",
            model_name="qwen2.5:0.5b",
        )


def test_registry_rejects_invalid_capability_types():
    with pytest.raises(ValueError, match="streaming"):
        ModelCapabilities(streaming=1)


@pytest.mark.parametrize(
    ("capabilities", "requirements", "expected"),
    [
        (
            ModelCapabilities(streaming=True),
            ModelCapabilities(streaming=True),
            True,
        ),
        (
            ModelCapabilities(streaming=False),
            ModelCapabilities(streaming=True),
            False,
        ),
        (
            ModelCapabilities(tool_calling=True),
            ModelCapabilities(tool_calling=True),
            True,
        ),
        (
            ModelCapabilities(tool_calling=False),
            ModelCapabilities(tool_calling=True),
            False,
        ),
        (
            ModelCapabilities(max_output_tokens=4096),
            ModelCapabilities(max_output_tokens=2048),
            True,
        ),
        (
            ModelCapabilities(max_output_tokens=1024),
            ModelCapabilities(max_output_tokens=2048),
            False,
        ),
        (
            ModelCapabilities(max_context_tokens=8192),
            ModelCapabilities(max_context_tokens=4096),
            True,
        ),
        (
            ModelCapabilities(max_context_tokens=2048),
            ModelCapabilities(max_context_tokens=4096),
            False,
        ),
    ],
)
def test_capability_compatibility(
    capabilities,
    requirements,
    expected,
):
    assert capabilities.supports(requirements) is expected


def test_registry_filters_workers_by_capabilities():
    registry = ModelRegistry()

    registry.register_deployment(
        deployment(
            "worker-stream",
            capabilities=ModelCapabilities(streaming=True),
        )
    )
    registry.register_deployment(
        deployment(
            "worker-standard",
            capabilities=ModelCapabilities(streaming=False),
        )
    )

    assert registry.eligible_worker_ids(
        "arcspot-chat",
        ModelCapabilities(streaming=True),
    ) == ("worker-stream",)

    # Streaming is optional: both workers are compatible.
    assert registry.eligible_worker_ids(
        "arcspot-chat",
        ModelCapabilities(streaming=False),
    ) == ("worker-standard", "worker-stream")


def test_registry_returns_empty_when_no_deployment_is_compatible():
    registry = ModelRegistry()

    registry.register_deployment(
        deployment(
            "worker-standard",
            capabilities=ModelCapabilities(streaming=False),
        )
    )

    assert registry.eligible_worker_ids(
        "arcspot-chat",
        ModelCapabilities(streaming=True),
    ) == ()


def test_registry_raises_for_unknown_model():
    registry = ModelRegistry()

    with pytest.raises(UnknownModelError, match="não está registrado"):
        registry.resolve("unknown-model")


def test_unregister_worker_removes_all_its_deployments():
    registry = ModelRegistry()

    registry.register_deployment(
        deployment("worker-a", model_id="arcspot-chat")
    )
    registry.register_deployment(
        deployment(
            "worker-a",
            model_id="arcspot-code",
            model_name="qwen-coder",
        )
    )
    registry.register_deployment(
        deployment(
            "worker-b",
            model_id="arcspot-chat",
            model_name="llama3.2",
        )
    )

    removed = registry.unregister_worker("worker-a")

    assert len(removed) == 2
    assert {item.model_id for item in removed} == {
        "arcspot-chat",
        "arcspot-code",
    }
    assert registry.list_models() == ("arcspot-chat",)
    assert registry.eligible_worker_ids("arcspot-chat") == ("worker-b",)


def test_unregister_unknown_worker_is_idempotent():
    registry = ModelRegistry()

    assert registry.unregister_worker("unknown-worker") == ()


def test_registry_returns_deterministic_order():
    registry = ModelRegistry()

    registry.register_deployment(deployment("worker-c"))
    registry.register_deployment(deployment("worker-a"))
    registry.register_deployment(deployment("worker-b"))

    assert registry.eligible_worker_ids("arcspot-chat") == (
        "worker-a",
        "worker-b",
        "worker-c",
    )


def test_concurrent_registration_preserves_all_deployments():
    registry = ModelRegistry()

    worker_ids = [f"worker-{index:03d}" for index in range(40)]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(
            executor.map(
                lambda worker_id: registry.register_deployment(
                    deployment(worker_id)
                ),
                worker_ids,
            )
        )

    assert registry.eligible_worker_ids("arcspot-chat") == tuple(
        sorted(worker_ids)
    )
    assert len(registry.list_deployments()) == 40


def test_deployment_is_immutable():
    item = deployment("worker-a")

    with pytest.raises(AttributeError):
        item.worker_id = "worker-b"


@pytest.mark.parametrize(
    "value",
    [True, False, 0, -1, 1.5, "1024"],
)
def test_capability_token_limits_reject_invalid_values(value):
    with pytest.raises(ValueError, match="inteiro >= 1"):
        ModelCapabilities(max_output_tokens=value)


def test_register_deployments_registers_batch_atomically():
    registry = ModelRegistry()

    deployments = (
        deployment("worker-a", model_id="arcspot-chat"),
        deployment(
            "worker-a",
            model_id="arcspot-code",
            model_name="qwen-coder",
        ),
    )

    registry.register_deployments(deployments)

    assert registry.list_models() == (
        "arcspot-chat",
        "arcspot-code",
    )
    assert len(registry.list_deployments()) == 2


def test_register_deployments_rejects_duplicate_inside_batch():
    registry = ModelRegistry()

    batch = (
        deployment("worker-a"),
        deployment("worker-a"),
    )

    with pytest.raises(ValueError, match="duplicado"):
        registry.register_deployments(batch)

    assert registry.list_models() == ()
    assert registry.list_deployments() == ()


def test_register_deployments_rolls_back_on_existing_conflict():
    registry = ModelRegistry()

    existing = deployment("worker-a")
    registry.register_deployment(existing)

    batch = (
        deployment(
            "worker-b",
            model_id="arcspot-code",
            model_name="qwen-coder",
        ),
        deployment("worker-a"),
    )

    with pytest.raises(ValueError, match="já oferece"):
        registry.register_deployments(batch)

    assert registry.list_models() == ("arcspot-chat",)
    assert registry.list_deployments() == (existing,)


def test_register_deployments_rolls_back_on_unexpected_write_failure():
    class FailingDict(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.writes = 0

        def __setitem__(self, key, value):
            self.writes += 1
            if self.writes == 2:
                raise RuntimeError("Falha injetada na segunda escrita")
            super().__setitem__(key, value)

        def copy(self):
            return FailingDict(self)

    registry = ModelRegistry()
    existing = deployment("worker-existing")
    registry.register_deployment(existing)

    original_workers = FailingDict(
        registry._deployments["arcspot-chat"]
    )
    registry._deployments["arcspot-chat"] = original_workers

    batch = (
        deployment("worker-a"),
        deployment("worker-b"),
    )

    with pytest.raises(
        RuntimeError,
        match="Falha injetada na segunda escrita",
    ):
        registry.register_deployments(batch)

    assert registry._deployments["arcspot-chat"] is original_workers
    assert registry.list_deployments() == (existing,)


@pytest.mark.parametrize(
    "requirements",
    [None, {}, "streaming", []],
)
def test_capabilities_reject_invalid_requirements(requirements):
    capabilities = ModelCapabilities()

    with pytest.raises(
        TypeError,
        match="requirements precisa ser ModelCapabilities",
    ):
        capabilities.supports(requirements)

def test_capabilities_reject_invalid_tool_calling_type():
    with pytest.raises(ValueError, match="tool_calling"):
        ModelCapabilities(tool_calling=1)


def test_deployment_rejects_invalid_capabilities_instance():
    with pytest.raises(ValueError, match="ModelCapabilities"):
        ModelDeployment(
            model_id="arcspot-chat",
            worker_id="worker-a",
            model_name="qwen2.5:0.5b",
            capabilities=object(),
        )


def test_register_deployments_accepts_empty_batch():
    registry = ModelRegistry()

    registry.register_deployments(())

    assert registry.list_models() == ()
    assert registry.list_deployments() == ()


def test_register_deployments_rejects_invalid_item():
    registry = ModelRegistry()

    with pytest.raises(TypeError, match="deployment precisa ser ModelDeployment"):
        registry.register_deployments((object(),))

    assert registry.list_models() == ()
    assert registry.list_deployments() == ()


@pytest.mark.parametrize("worker_id", [None, "", " "])
def test_unregister_worker_rejects_invalid_worker_id(worker_id):
    registry = ModelRegistry()

    with pytest.raises(ValueError, match="worker_id"):
        registry.unregister_worker(worker_id)


@pytest.mark.parametrize("model_id", [None, "", " "])
def test_resolve_rejects_invalid_model_id(model_id):
    registry = ModelRegistry()

    with pytest.raises(ValueError, match="model_id"):
        registry.resolve(model_id)


def test_unregister_missing_worker_preserves_existing_deployments():
    registry = ModelRegistry()
    existing = deployment("worker-a")
    registry.register_deployment(existing)

    assert registry.unregister_worker("worker-missing") == ()
    assert registry.resolve("arcspot-chat") == (existing,)


def test_eligible_worker_ids_rejects_invalid_requirements():
    registry = ModelRegistry()

    with pytest.raises(TypeError, match="requirements precisa ser ModelCapabilities"):
        registry.eligible_worker_ids("arcspot-chat", object())

def test_concurrent_registration_rejects_duplicate_deployments():
    registry = ModelRegistry()
    workers = 32
    barrier = Barrier(workers)
    item = deployment("worker-race")

    def register(_):
        barrier.wait(timeout=10)

        try:
            registry.register_deployment(item)
            return "registered"
        except ValueError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(register, range(workers)))

    assert results.count("registered") == 1
    assert results.count("duplicate") == workers - 1
    assert registry.list_deployments() == (item,)


def test_batch_registration_and_removal_are_atomic_under_concurrent_reads():
    registry = ModelRegistry()
    workers = 5
    barrier = Barrier(workers)
    iterations = 100

    batch = (
        deployment("worker-atomic", model_id="arcspot-chat"),
        deployment(
            "worker-atomic",
            model_id="arcspot-code",
            model_name="qwen-coder",
        ),
    )

    def writer():
        barrier.wait(timeout=10)

        for _ in range(iterations):
            registry.register_deployments(batch)
            removed = registry.unregister_worker("worker-atomic")
            assert len(removed) == 2

    def reader():
        barrier.wait(timeout=10)

        for _ in range(iterations * 3):
            snapshot = registry.list_deployments()
            assert len(snapshot) in (0, 2)

            if snapshot:
                keys = {
                    (item.model_id, item.worker_id)
                    for item in snapshot
                }
                assert keys == {
                    ("arcspot-chat", "worker-atomic"),
                    ("arcspot-code", "worker-atomic"),
                }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(writer),
            *(executor.submit(reader) for _ in range(workers - 1)),
        ]

        for future in futures:
            future.result(timeout=30)

    assert registry.list_deployments() == ()
