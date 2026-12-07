import asyncio
from types import SimpleNamespace

import pytest

from app.orchestration import (
    InferenceOrchestrator,
    NoAvailableWorker,
    WorkerRecord,
    WorkerRegistry,
)


@pytest.fixture
def infrastructure():
    registry = WorkerRegistry()
    orchestrator = InferenceOrchestrator(registry)

    def register(name, capacity=2048, concurrency=4, health="HEALTHY"):
        worker = WorkerRecord(
            worker_id=f"token-test-{name}",
            provider=SimpleNamespace(name="mock"),
            max_concurrency=concurrency,
            health_status=health,
            token_capacity=capacity,
        )
        registry.register(worker)
        return worker

    yield orchestrator, register

    for worker in registry.list_workers():
        if worker.active_requests == 0:
            registry.unregister(worker.worker_id)


@pytest.mark.asyncio
async def test_atomic_slot_and_token_reservation(infrastructure):
    orchestrator, register = infrastructure
    worker = register("atomic")

    lease = await orchestrator.acquire(token_count=700)

    assert worker.active_requests == 1
    assert worker.token_budget.reserved == 700
    assert worker.token_budget.available == 1348

    await lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_token_capacity_exhaustion(infrastructure):
    orchestrator, register = infrastructure
    worker = register("exhaustion")

    first = await orchestrator.acquire(token_count=700)
    second = await orchestrator.acquire(token_count=700)

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(token_count=700)

    assert worker.active_requests == 2
    assert worker.token_budget.reserved == 1400

    await first.release()
    await second.release()

    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_exact_token_capacity(infrastructure):
    orchestrator, register = infrastructure
    worker = register("exact")

    lease = await orchestrator.acquire(token_count=2048)

    assert worker.token_budget.available == 0

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(token_count=1)

    await lease.release()

    assert worker.token_budget.available == 2048


@pytest.mark.asyncio
async def test_oversized_request_rejected(infrastructure):
    orchestrator, register = infrastructure
    worker = register("oversized")

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(token_count=2049)

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_concurrent_reservations_never_oversubscribe(infrastructure):
    orchestrator, register = infrastructure
    worker = register("concurrent", concurrency=32)

    results = await asyncio.gather(
        *(
            orchestrator.acquire(token_count=700)
            for _ in range(32)
        ),
        return_exceptions=True,
    )

    leases = [
        result for result in results
        if not isinstance(result, BaseException)
    ]

    failures = [
        result for result in results
        if isinstance(result, BaseException)
    ]

    assert len(leases) == 2
    assert len(failures) == 30
    assert all(isinstance(error, NoAvailableWorker) for error in failures)

    assert worker.active_requests == 2
    assert worker.token_budget.reserved == 1400

    await asyncio.gather(*(lease.release() for lease in leases))

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_routes_to_worker_with_available_tokens(infrastructure):
    orchestrator, register = infrastructure
    first = register("a", capacity=1000)
    second = register("b", capacity=4096)

    lease = await orchestrator.acquire(token_count=1500)

    assert lease.worker is second
    assert first.token_budget.reserved == 0
    assert second.token_budget.reserved == 1500

    await lease.release()


@pytest.mark.asyncio
async def test_respects_worker_concurrency_limit(infrastructure):
    orchestrator, register = infrastructure
    worker = register("slots", concurrency=1)

    lease = await orchestrator.acquire(token_count=100)

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(token_count=100)

    assert worker.token_budget.reserved == 100

    await lease.release()


@pytest.mark.asyncio
async def test_idempotent_concurrent_release(infrastructure):
    orchestrator, register = infrastructure
    worker = register("idempotent")

    lease = await orchestrator.acquire(token_count=700)

    await asyncio.gather(*(lease.release() for _ in range(16)))

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_release_survives_caller_cancellation(infrastructure):
    orchestrator, register = infrastructure
    worker = register("cancellation")

    lease = await orchestrator.acquire(token_count=700)

    await orchestrator._lock.acquire()

    try:
        task = asyncio.create_task(lease.release())
        await asyncio.sleep(0)

        assert lease._release_task is not None

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert worker.token_budget.reserved == 700
    finally:
        orchestrator._lock.release()

    await lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_budgeted_worker_requires_token_count(infrastructure):
    orchestrator, register = infrastructure
    worker = register("missing-count")

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_legacy_worker_without_token_budget(infrastructure):
    orchestrator, register = infrastructure
    worker = register("legacy", capacity=None)

    lease = await orchestrator.acquire()

    assert worker.active_requests == 1
    assert worker.token_budget is None

    await lease.release()

    assert worker.active_requests == 0


@pytest.mark.asyncio
async def test_worker_exclusion_preserves_token_budget(infrastructure):
    orchestrator, register = infrastructure
    worker = register("excluded")

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(
            token_count=700,
            exclude_worker_ids={worker.worker_id},
        )

    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_cancelled_acquisition_does_not_reserve_tokens(infrastructure):
    orchestrator, register = infrastructure
    worker = register("cancel-acquire")

    await orchestrator._lock.acquire()

    try:
        task = asyncio.create_task(
            orchestrator.acquire(token_count=700)
        )

        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        orchestrator._lock.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [0, -1, True, False, 1.5, "700"])
async def test_invalid_token_count(infrastructure, tokens):
    orchestrator, register = infrastructure
    worker = register("invalid")

    with pytest.raises(ValueError):
        await orchestrator.acquire(token_count=tokens)

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0



def make_token_request():
    from app.schemas import ChatCompletionRequest

    return ChatCompletionRequest(
        messages=[{"role": "user", "content": "Explain KV cache."}],
        max_tokens=32,
    )


def configure_tokenizer(worker, count):
    async def count_prompt_tokens(request):
        return count

    worker.provider.count_prompt_tokens = count_prompt_tokens


@pytest.mark.asyncio
async def test_request_reserves_prompt_and_output_tokens(infrastructure):
    orchestrator, register = infrastructure
    worker = register("request-budget")

    configure_tokenizer(worker, 600)

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert worker.token_budget.reserved == 632
        assert worker.token_budget.available == 1416
        assert worker.active_requests == 1
    finally:
        await lease.release()

    assert worker.token_budget.reserved == 0
    assert worker.active_requests == 0


@pytest.mark.asyncio
async def test_request_uses_worker_specific_token_counts(infrastructure):
    orchestrator, register = infrastructure

    first = register("native-a", capacity=1000)
    second = register("native-b", capacity=1000)

    configure_tokenizer(first, 980)
    configure_tokenizer(second, 500)

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert lease.worker is second
        assert first.token_budget.reserved == 0
        assert second.token_budget.reserved == 532
    finally:
        await lease.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [None, 0, -1, True, 1.5, "600"])
async def test_request_rejects_invalid_native_count(
    infrastructure,
    count,
):
    orchestrator, register = infrastructure
    worker = register("invalid-native")

    configure_tokenizer(worker, count)

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire_for_request(
            make_token_request()
        )

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_request_routes_around_failed_tokenizer(infrastructure):
    orchestrator, register = infrastructure

    first = register("failed-native")
    second = register("working-native")

    async def failing_tokenizer(request):
        raise RuntimeError("Tokenizer unavailable")

    first.provider.count_prompt_tokens = failing_tokenizer
    configure_tokenizer(second, 600)

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert lease.worker is second
        assert first.token_budget.reserved == 0
        assert second.token_budget.reserved == 632
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_request_preserves_legacy_worker(infrastructure):
    orchestrator, register = infrastructure
    worker = register("legacy-native", capacity=None)

    async def forbidden_tokenizer(request):
        pytest.fail("Legacy worker must not require tokenization")

    worker.provider.count_prompt_tokens = forbidden_tokenizer

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert lease.worker is worker
        assert worker.active_requests == 1
        assert worker.token_budget is None
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_native_tokenization_does_not_hold_routing_lock(
    infrastructure,
):
    orchestrator, register = infrastructure
    worker = register("unlocked-native")

    async def count_prompt_tokens(request):
        assert not orchestrator._lock.locked()

        await asyncio.wait_for(
            orchestrator.snapshot(),
            timeout=1,
        )

        return 600

    worker.provider.count_prompt_tokens = count_prompt_tokens

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert worker.token_budget.reserved == 632
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_request_rejects_stale_worker_token_count(infrastructure):
    orchestrator, register = infrastructure
    worker = register("stale-native")
    replacement = None

    async def count_prompt_tokens(request):
        nonlocal replacement

        await orchestrator.unregister_worker(worker.worker_id)

        replacement = register(
            "stale-native",
            capacity=4096,
        )

        configure_tokenizer(replacement, 1200)

        return 600

    worker.provider.count_prompt_tokens = count_prompt_tokens

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire_for_request(
            make_token_request()
        )

    assert replacement is not None
    assert replacement is not worker
    assert replacement.active_requests == 0
    assert replacement.token_budget.reserved == 0

    lease = await orchestrator.acquire_for_request(
        make_token_request()
    )

    try:
        assert lease.worker is replacement
        assert replacement.token_budget.reserved == 1232
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_cancelled_native_count_does_not_reserve_capacity(
    infrastructure,
):
    orchestrator, register = infrastructure
    worker = register("cancel-native")

    entered = asyncio.Event()
    exited = asyncio.Event()

    async def count_prompt_tokens(request):
        entered.set()

        try:
            await asyncio.Future()
        finally:
            exited.set()

    worker.provider.count_prompt_tokens = count_prompt_tokens

    task = asyncio.create_task(
        orchestrator.acquire_for_request(make_token_request())
    )

    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
    finally:
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert exited.is_set()
    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0



# ============================================================
# TOKEN BUDGET PROMETHEUS METRICS
# ============================================================

def read_token_budget_metrics(worker_id):
    from prometheus_client import REGISTRY

    labels = {
        "worker": worker_id,
        "provider": "mock",
    }

    names = (
        "arcspot_worker_token_capacity",
        "arcspot_worker_reserved_tokens",
        "arcspot_worker_available_tokens",
        "arcspot_worker_token_utilization_ratio",
    )

    return tuple(
        REGISTRY.get_sample_value(name, labels)
        for name in names
    )


@pytest.mark.asyncio
async def test_token_budget_metrics_follow_lifecycle(
    infrastructure,
):
    orchestrator, register = infrastructure
    worker = register("metric-lifecycle")
    leases = []

    try:
        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 0, 2048, 0.0
        )

        first = await orchestrator.acquire(
            token_count=512
        )
        leases.append(first)

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 512, 1536, 0.25
        )

        second = await orchestrator.acquire(
            token_count=256
        )
        leases.append(second)

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 768, 1280, 0.375
        )

        await first.release()

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 256, 1792, 0.125
        )

        await first.release()

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 256, 1792, 0.125
        )

        await second.release()

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 0, 2048, 0.0
        )

        await orchestrator.unregister_worker(
            worker.worker_id
        )

        assert read_token_budget_metrics(worker.worker_id) == (
            None, None, None, None
        )

    finally:
        for lease in leases:
            await lease.release()


@pytest.mark.asyncio
async def test_token_budget_metrics_absent_for_legacy_worker(
    infrastructure,
):
    orchestrator, register = infrastructure

    worker = register(
        "metric-legacy",
        capacity=None,
    )

    assert read_token_budget_metrics(worker.worker_id) == (
        None, None, None, None
    )

    lease = await orchestrator.acquire()

    try:
        assert worker.active_requests == 1

        assert read_token_budget_metrics(worker.worker_id) == (
            None, None, None, None
        )

    finally:
        await lease.release()

    assert worker.active_requests == 0

    assert read_token_budget_metrics(worker.worker_id) == (
        None, None, None, None
    )


def test_token_budget_metrics_registration_rollback(
    infrastructure,
    monkeypatch,
):
    import app.orchestration as module
    from prometheus_client import REGISTRY

    orchestrator, register = infrastructure

    def fail_labels(*labels):
        raise RuntimeError(
            "Simulated token metric failure"
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            module.WORKER_TOKEN_UTILIZATION,
            "labels",
            fail_labels,
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated token metric failure",
        ):
            register("metric-rollback")

    worker_id = "token-test-metric-rollback"

    assert orchestrator.registry.list_workers() == ()

    assert read_token_budget_metrics(worker_id) == (
        None, None, None, None
    )

    labels = {
        "worker": worker_id,
        "provider": "mock",
    }

    for name in (
        "arcspot_worker_active_requests",
        "arcspot_worker_max_concurrency",
        "arcspot_worker_utilization_ratio",
        "arcspot_worker_available_capacity",
    ):
        assert REGISTRY.get_sample_value(
            name, labels
        ) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["acquire", "release"])
async def test_token_budget_metrics_failure_preserves_reservations(
    infrastructure,
    monkeypatch,
    phase,
):
    import app.orchestration as module

    orchestrator, register = infrastructure

    worker = register(f"metric-failure-{phase}")
    leases = []

    def fail_labels(*labels):
        raise RuntimeError(
            "Simulated token metric failure"
        )

    try:
        if phase == "release":
            lease = await orchestrator.acquire(
                token_count=512
            )
            leases.append(lease)

        with monkeypatch.context() as patch:
            patch.setattr(
                module.WORKER_TOKEN_UTILIZATION,
                "labels",
                fail_labels,
            )

            if phase == "acquire":
                lease = await orchestrator.acquire(
                    token_count=512
                )
                leases.append(lease)

                assert worker.active_requests == 1
                assert worker.token_budget.reserved == 512

            else:
                await lease.release()

                assert worker.active_requests == 0
                assert worker.token_budget.reserved == 0

            assert read_token_budget_metrics(worker.worker_id) == (
                None, None, None, None
            )

        if phase == "acquire":
            await lease.release()

        recovery = await orchestrator.acquire(
            token_count=256
        )
        leases.append(recovery)

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 256, 1792, 0.125
        )

        await recovery.release()

        assert worker.active_requests == 0
        assert worker.token_budget.reserved == 0

        assert read_token_budget_metrics(worker.worker_id) == (
            2048, 0, 2048, 0.0
        )

    finally:
        for lease in leases:
            await lease.release()


@pytest.mark.asyncio
async def test_token_budget_metrics_unregister_retry(
    infrastructure,
    monkeypatch,
):
    import app.orchestration as module

    orchestrator, register = infrastructure
    worker = register("metric-unregister-retry")

    original_remove = (
        module.WORKER_RESERVED_TOKENS.remove
    )

    calls = 0

    def fail_once(*labels):
        nonlocal calls

        calls += 1

        if calls == 1:
            raise RuntimeError(
                "Simulated token cleanup failure"
            )

        return original_remove(*labels)

    with monkeypatch.context() as patch:
        patch.setattr(
            module.WORKER_RESERVED_TOKENS,
            "remove",
            fail_once,
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated token cleanup failure",
        ):
            await orchestrator.unregister_worker(
                worker.worker_id
            )

        assert orchestrator.registry.get(
            worker.worker_id
        ) is worker

        assert read_token_budget_metrics(worker.worker_id) == (
            None, 0, None, None
        )

        removed = await orchestrator.unregister_worker(
            worker.worker_id
        )

        assert removed is worker
        assert calls == 2

    assert orchestrator.registry.list_workers() == ()

    assert read_token_budget_metrics(worker.worker_id) == (
        None, None, None, None
    )



# ============================================================
# TOKENIZATION TELEMETRY
# ============================================================

def read_tokenization_telemetry(outcome):
    from prometheus_client import REGISTRY

    active = REGISTRY.get_sample_value(
        "arcspot_tokenization_active"
    )

    duration_count = REGISTRY.get_sample_value(
        "arcspot_tokenization_duration_seconds_count"
    )

    duration_sum = REGISTRY.get_sample_value(
        "arcspot_tokenization_duration_seconds_sum"
    )

    outcome_count = REGISTRY.get_sample_value(
        "arcspot_tokenization_requests_total",
        {"outcome": outcome},
    ) or 0

    return (
        active,
        duration_count,
        duration_sum,
        outcome_count,
    )


def telemetry_request():
    from app.schemas import ChatCompletionRequest

    return ChatCompletionRequest(
        model="arcspot-chat",
        messages=[
            {
                "role": "user",
                "content": "Tokenization telemetry probe",
            }
        ],
        max_tokens=32,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "error",
        "invalid",
        "context_limit",
        "cancelled",
    ],
)
async def test_tokenization_telemetry_records_outcome(
    infrastructure,
    outcome,
):
    from app.model_registry import (
        ModelCapabilities,
        ModelDeployment,
    )

    orchestrator, register = infrastructure
    worker = register(f"telemetry-{outcome}")

    before = read_tokenization_telemetry(outcome)

    assert before[0] == 0

    entered = asyncio.Event()
    observations = []
    lease = None

    async def native_count(request):
        observations.append(
            read_tokenization_telemetry(outcome)[0]
        )

        entered.set()

        if outcome == "cancelled":
            await asyncio.Future()

        if outcome == "error":
            raise RuntimeError("Native tokenizer failure")

        if outcome == "invalid":
            return None

        return 60

    worker.provider.count_prompt_tokens = native_count

    deployments = None

    if outcome == "context_limit":
        deployments = {
            worker.worker_id: ModelDeployment(
                model_id="arcspot-chat",
                worker_id=worker.worker_id,
                model_name="internal-telemetry-model",
                capabilities=ModelCapabilities(
                    max_context_tokens=91,
                ),
            )
        }

    async def acquire():
        return await orchestrator.acquire_for_request(
            telemetry_request(),
            deployments=deployments,
        )

    try:
        if outcome == "success":
            lease = await asyncio.wait_for(
                acquire(),
                timeout=5,
            )

            assert worker.token_budget.reserved == 92

        elif outcome == "cancelled":
            task = asyncio.create_task(acquire())

            try:
                await asyncio.wait_for(
                    entered.wait(),
                    timeout=5,
                )

                assert read_tokenization_telemetry(
                    outcome
                )[0] == 1

                task.cancel()

                with pytest.raises(asyncio.CancelledError):
                    await task

            finally:
                if not task.done():
                    task.cancel()

                await asyncio.gather(
                    task,
                    return_exceptions=True,
                )

        else:
            with pytest.raises(NoAvailableWorker):
                await asyncio.wait_for(
                    acquire(),
                    timeout=5,
                )

        after = read_tokenization_telemetry(outcome)

        assert observations == [1]
        assert after[0] == 0
        assert after[1] - before[1] == 1
        assert after[2] >= before[2]
        assert after[3] - before[3] == 1

        if outcome != "success":
            assert worker.active_requests == 0
            assert worker.token_budget.reserved == 0

    finally:
        if lease is not None:
            await lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric_name", "method_name"),
    [
        ("TOKENIZATION_ACTIVE", "inc"),
        ("TOKENIZATION_DURATION", "observe"),
        ("TOKENIZATION_REQUESTS", "labels"),
    ],
)
async def test_tokenization_telemetry_failure_isolation(
    infrastructure,
    monkeypatch,
    metric_name,
    method_name,
):
    import app.orchestration as module

    orchestrator, register = infrastructure
    worker = register("telemetry-failure")

    async def native_count(request):
        return 60

    worker.provider.count_prompt_tokens = native_count

    before = read_tokenization_telemetry("success")

    def fail_metric(*args, **kwargs):
        raise RuntimeError("Simulated telemetry failure")

    metric = getattr(module, metric_name)

    lease = None

    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                metric,
                method_name,
                fail_metric,
            )

            lease = await asyncio.wait_for(
                orchestrator.acquire_for_request(
                    telemetry_request()
                ),
                timeout=5,
            )

        assert lease.worker is worker
        assert worker.active_requests == 1
        assert worker.token_budget.reserved == 92

        after = read_tokenization_telemetry("success")

        assert after[0] == before[0]

        expected_duration_delta = (
            0 if metric_name == "TOKENIZATION_DURATION" else 1
        )

        expected_counter_delta = (
            0 if metric_name == "TOKENIZATION_REQUESTS" else 1
        )

        assert (
            after[1] - before[1]
            == expected_duration_delta
        )

        assert (
            after[3] - before[3]
            == expected_counter_delta
        )

    finally:
        if lease is not None:
            await lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0



# ============================================================
# TOKEN BUDGET REJECTION TELEMETRY
# ============================================================

def read_token_budget_rejections():
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(
        "arcspot_token_budget_rejections_total"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["exhausted", "oversized"],
)
async def test_token_budget_rejection_telemetry_counts_once(
    infrastructure,
    scenario,
):
    orchestrator, register = infrastructure

    workers = [
        register(
            "rejection-count-a",
            capacity=100,
        ),
        register(
            "rejection-count-b",
            capacity=100,
        ),
    ]

    before = read_token_budget_rejections()
    leases = []

    try:
        if scenario == "exhausted":
            for _ in range(2):
                lease = await orchestrator.acquire(
                    token_count=70
                )
                leases.append(lease)

            assert all(
                worker.token_budget.reserved == 70
                for worker in workers
            )

            demand = 40

        else:
            demand = 101

        # Both workers still have available inference slots.
        assert all(
            worker.active_requests < worker.max_concurrency
            for worker in workers
        )

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire(
                token_count=demand
            )

        # Two blocked workers, but only one failed routing attempt.
        assert read_token_budget_rejections() == before + 1

        for lease in leases:
            await lease.release()

        recovery = await orchestrator.acquire(
            token_count=40
        )

        leases.append(recovery)

        assert recovery.worker.token_budget.reserved == 40

        # Successful routing does not increment rejection metrics.
        assert read_token_budget_rejections() == before + 1

    finally:
        for lease in leases:
            await lease.release()

    assert all(
        worker.active_requests == 0
        and worker.token_budget.reserved == 0
        for worker in workers
    )


@pytest.mark.asyncio
async def test_token_budget_rejection_telemetry_alternative_worker(
    infrastructure,
):
    orchestrator, register = infrastructure

    first = register(
        "rejection-alternative-a",
        capacity=100,
    )

    second = register(
        "rejection-alternative-b",
        capacity=200,
    )

    before = read_token_budget_rejections()

    lease = await orchestrator.acquire(
        token_count=150
    )

    try:
        assert lease.worker is second
        assert first.token_budget.reserved == 0
        assert second.token_budget.reserved == 150

        assert read_token_budget_rejections() == before

    finally:
        await lease.release()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "slots",
        "missing_count",
        "tokenizer",
        "unhealthy",
        "excluded",
        "context_limit",
    ],
)
async def test_token_budget_rejection_telemetry_other_failures(
    infrastructure,
    reason,
):
    from app.model_registry import (
        ModelCapabilities,
        ModelDeployment,
    )

    orchestrator, register = infrastructure

    worker = register(
        f"rejection-other-{reason}",
        capacity=100,
        concurrency=1,
        health=(
            "UNHEALTHY"
            if reason == "unhealthy"
            else "HEALTHY"
        ),
    )

    before = read_token_budget_rejections()

    held_lease = None

    try:
        if reason == "slots":
            held_lease = await orchestrator.acquire(
                token_count=70
            )

        with pytest.raises(NoAvailableWorker):
            if reason == "missing_count":
                await orchestrator.acquire()

            elif reason == "excluded":
                await orchestrator.acquire(
                    token_count=150,
                    exclude_worker_ids={worker.worker_id},
                )

            elif reason == "tokenizer":

                async def unavailable_tokenizer(request):
                    raise RuntimeError(
                        "Simulated tokenizer failure"
                    )

                worker.provider.count_prompt_tokens = (
                    unavailable_tokenizer
                )

                await orchestrator.acquire_for_request(
                    telemetry_request()
                )

            elif reason == "context_limit":

                async def native_count(request):
                    return 60

                worker.provider.count_prompt_tokens = (
                    native_count
                )

                deployment = ModelDeployment(
                    model_id="arcspot-chat",
                    worker_id=worker.worker_id,
                    model_name="internal-context-test",
                    capabilities=ModelCapabilities(
                        max_context_tokens=91,
                    ),
                )

                await orchestrator.acquire_for_request(
                    telemetry_request(),
                    deployments={
                        worker.worker_id: deployment,
                    },
                )

            else:
                await orchestrator.acquire(
                    token_count=150
                )

        assert read_token_budget_rejections() == before

        if held_lease is not None:
            assert worker.active_requests == 1
            assert worker.token_budget.reserved == 70
        else:
            assert worker.active_requests == 0
            assert worker.token_budget.reserved == 0

    finally:
        if held_lease is not None:
            await held_lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_token_budget_rejection_telemetry_failure_isolation(
    infrastructure,
    monkeypatch,
):
    import app.orchestration as module

    orchestrator, register = infrastructure

    worker = register(
        "rejection-metric-failure",
        capacity=100,
    )

    before = read_token_budget_rejections()
    attempts = []

    def fail_counter():
        attempts.append("increment")

        raise RuntimeError(
            "Simulated rejection metric failure"
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            module.TOKEN_BUDGET_REJECTIONS,
            "inc",
            fail_counter,
        )

        with pytest.raises(NoAvailableWorker):
            await orchestrator.acquire(
                token_count=101
            )

        assert attempts == ["increment"]

        assert worker.active_requests == 0
        assert worker.token_budget.reserved == 0

    assert read_token_budget_rejections() == before

    with pytest.raises(NoAvailableWorker):
        await orchestrator.acquire(
            token_count=101
        )

    assert read_token_budget_rejections() == before + 1

    lease = await orchestrator.acquire(
        token_count=50
    )

    try:
        assert worker.token_budget.reserved == 50
        assert read_token_budget_rejections() == before + 1

    finally:
        await lease.release()

    assert worker.active_requests == 0
    assert worker.token_budget.reserved == 0



# ============================================================
# TOKEN-AWARE CAPACITY PRESSURE ROUTING
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "performance_history",
    [False, True],
)
async def test_token_pressure_routing_prefers_lower_pressure(
    infrastructure,
    performance_history,
):
    from app.worker_performance import WorkerPerformanceTracker

    orchestrator, register = infrastructure

    first = register("pressure-a")
    second = register("pressure-b")

    leases = []

    try:
        first_lease = await orchestrator.acquire(
            eligible_worker_ids={first.worker_id},
            token_count=1536,
        )
        leases.append(first_lease)

        second_lease = await orchestrator.acquire(
            eligible_worker_ids={second.worker_id},
            token_count=256,
        )
        leases.append(second_lease)

        assert first.active_requests == 1
        assert second.active_requests == 1

        assert first.token_budget.utilization == 0.75
        assert second.token_budget.utilization == 0.125

        if performance_history:
            tracker = WorkerPerformanceTracker()

            orchestrator.performance_tracker = tracker

            for worker in (first, second):
                for _ in range(3):
                    tracker.record_success(
                        worker.worker_id,
                        worker.provider_name,
                        0.10,
                    )

                snapshot = tracker.get_snapshot(
                    worker.worker_id,
                    worker.provider_name,
                )

                assert snapshot.successful_executions == 3

        selected = await orchestrator.acquire(
            token_count=128
        )
        leases.append(selected)

        assert selected.worker is second

        assert first.token_budget.reserved == 1536
        assert second.token_budget.reserved == 384

    finally:
        for lease in reversed(leases):
            await lease.release()

        for worker in (first, second):
            await orchestrator.unregister_worker(
                worker.worker_id
            )

    assert first.active_requests == 0
    assert second.active_requests == 0
    assert first.token_budget.reserved == 0
    assert second.token_budget.reserved == 0


@pytest.mark.asyncio
async def test_token_pressure_routing_preserves_health_priority(
    infrastructure,
):
    orchestrator, register = infrastructure

    healthy = register(
        "pressure-healthy",
        health="HEALTHY",
    )

    degraded = register(
        "pressure-degraded",
        health="DEGRADED",
    )

    leases = []

    try:
        held = await orchestrator.acquire(
            eligible_worker_ids={healthy.worker_id},
            token_count=1536,
        )
        leases.append(held)

        assert healthy.token_budget.utilization == 0.75
        assert degraded.token_budget.utilization == 0

        selected = await orchestrator.acquire(
            token_count=128
        )
        leases.append(selected)

        assert selected.worker is healthy

        assert healthy.token_budget.reserved == 1664
        assert degraded.token_budget.reserved == 0

    finally:
        for lease in reversed(leases):
            await lease.release()


@pytest.mark.asyncio
async def test_token_pressure_routing_respects_slot_pressure(
    infrastructure,
):
    orchestrator, register = infrastructure

    first = register(
        "pressure-slots-a",
        concurrency=2,
    )

    second = register(
        "pressure-slots-b",
        concurrency=4,
    )

    leases = []

    try:
        held_first = await orchestrator.acquire(
            eligible_worker_ids={first.worker_id},
            token_count=128,
        )
        leases.append(held_first)

        held_second = await orchestrator.acquire(
            eligible_worker_ids={second.worker_id},
            token_count=768,
        )
        leases.append(held_second)

        # First worker:
        # slot pressure = 0.50
        # token pressure = 0.0625
        # effective pressure = 0.50

        # Second worker:
        # slot pressure = 0.25
        # token pressure = 0.375
        # effective pressure = 0.375

        assert first.active_requests == 1
        assert second.active_requests == 1

        assert first.token_budget.utilization == 0.0625
        assert second.token_budget.utilization == 0.375

        selected = await orchestrator.acquire(
            token_count=128
        )
        leases.append(selected)

        assert selected.worker is second

        assert first.token_budget.reserved == 128
        assert second.token_budget.reserved == 896

    finally:
        for lease in reversed(leases):
            await lease.release()


@pytest.mark.asyncio
async def test_token_pressure_routing_supports_mixed_worker_pool(
    infrastructure,
):
    orchestrator, register = infrastructure

    budgeted = register("pressure-mixed-a")

    legacy = register(
        "pressure-mixed-b",
        capacity=None,
    )

    leases = []

    try:
        held_budgeted = await orchestrator.acquire(
            eligible_worker_ids={budgeted.worker_id},
            token_count=1536,
        )
        leases.append(held_budgeted)

        held_legacy = await orchestrator.acquire(
            eligible_worker_ids={legacy.worker_id},
        )
        leases.append(held_legacy)

        assert budgeted.active_requests == 1
        assert legacy.active_requests == 1

        assert budgeted.token_budget.utilization == 0.75
        assert legacy.token_budget is None

        selected = await orchestrator.acquire(
            token_count=128
        )
        leases.append(selected)

        assert selected.worker is legacy

        assert legacy.active_requests == 2
        assert budgeted.token_budget.reserved == 1536

    finally:
        for lease in reversed(leases):
            await lease.release()

    assert budgeted.active_requests == 0
    assert budgeted.token_budget.reserved == 0
    assert legacy.active_requests == 0
