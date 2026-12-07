import asyncio

import pytest

import app.main as main_module


class RecordingGauge:
    def __init__(self):
        self.values = []

    def set(self, value):
        self.values.append(value)


class ControlledResourceMonitor:
    def __init__(self, samples, interval_seconds=0.01):
        self.samples = iter(samples)
        self.interval_seconds = interval_seconds
        self.sample_requested = asyncio.Event()

    def latest_sample(self):
        self.sample_requested.set()
        return next(self.samples, None)


def install_recording_gauges(monkeypatch):
    names = (
        "SYSTEM_CPU",
        "SYSTEM_MEMORY",
        "SYSTEM_MEMORY_USED",
        "SYSTEM_MEMORY_AVAILABLE",
        "PROCESS_CPU",
        "PROCESS_MEMORY_RSS",
        "PROCESS_MEMORY_PERCENT",
        "PROCESS_THREADS",
    )

    gauges = {}

    for name in names:
        gauge = RecordingGauge()
        gauges[name] = gauge
        monkeypatch.setattr(main_module, name, gauge)

    return gauges


async def wait_for_sample_request(monitor):
    await asyncio.wait_for(
        monitor.sample_requested.wait(),
        timeout=2,
    )
    monitor.sample_requested.clear()


@pytest.mark.asyncio
async def test_publisher_updates_system_and_process_gauges(monkeypatch):
    gauges = install_recording_gauges(monkeypatch)

    sample = {
        "system": {
            "cpu_percent": 42.5,
            "memory_percent": 63.0,
            "memory_used_bytes": 4096,
            "memory_available_bytes": 8192,
        },
        "processes": {
            "benchmark_client": {
                "status": "running",
                "cpu_percent": 12.5,
                "rss_bytes": 2048,
                "memory_percent": 3.5,
                "threads": 7,
            },
        },
    }

    monitor = ControlledResourceMonitor([sample])
    task = asyncio.create_task(
        main_module._publish_resource_metrics(monitor)
    )

    try:
        await wait_for_sample_request(monitor)

        assert gauges["SYSTEM_CPU"].values == [42.5]
        assert gauges["SYSTEM_MEMORY"].values == [63.0]
        assert gauges["SYSTEM_MEMORY_USED"].values == [4096]
        assert gauges["SYSTEM_MEMORY_AVAILABLE"].values == [8192]

        assert gauges["PROCESS_CPU"].values == [12.5]
        assert gauges["PROCESS_MEMORY_RSS"].values == [2048]
        assert gauges["PROCESS_MEMORY_PERCENT"].values == [3.5]
        assert gauges["PROCESS_THREADS"].values == [7]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_publisher_ignores_missing_metric_values(monkeypatch):
    gauges = install_recording_gauges(monkeypatch)

    sample = {
        "system": {
            "cpu_percent": None,
            "memory_percent": 50.0,
            "memory_used_bytes": None,
            "memory_available_bytes": 4096,
        },
        "processes": {
            "benchmark_client": {
                "status": "running",
                "cpu_percent": None,
                "rss_bytes": 1024,
                "memory_percent": None,
                "threads": 4,
            },
        },
    }

    monitor = ControlledResourceMonitor([sample])
    task = asyncio.create_task(
        main_module._publish_resource_metrics(monitor)
    )

    try:
        await wait_for_sample_request(monitor)

        assert gauges["SYSTEM_CPU"].values == []
        assert gauges["SYSTEM_MEMORY"].values == [50.0]
        assert gauges["SYSTEM_MEMORY_USED"].values == []
        assert gauges["SYSTEM_MEMORY_AVAILABLE"].values == [4096]

        assert gauges["PROCESS_CPU"].values == []
        assert gauges["PROCESS_MEMORY_RSS"].values == [1024]
        assert gauges["PROCESS_MEMORY_PERCENT"].values == []
        assert gauges["PROCESS_THREADS"].values == [4]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["stopped", "pid_reused", "unavailable", "inaccessible"],
)
async def test_publisher_skips_process_metrics_for_unavailable_statuses(
    monkeypatch,
    status,
):
    gauges = install_recording_gauges(monkeypatch)

    sample = {
        "system": {
            "cpu_percent": 20.0,
            "memory_percent": 40.0,
            "memory_used_bytes": 2048,
            "memory_available_bytes": 4096,
        },
        "processes": {
            "benchmark_client": {
                "status": status,
                "cpu_percent": 10.0,
                "rss_bytes": 1024,
                "memory_percent": 2.0,
                "threads": 3,
            },
        },
    }

    monitor = ControlledResourceMonitor([sample])
    task = asyncio.create_task(
        main_module._publish_resource_metrics(monitor)
    )

    try:
        await wait_for_sample_request(monitor)

        assert gauges["SYSTEM_CPU"].values == [20.0]
        assert gauges["SYSTEM_MEMORY"].values == [40.0]
        assert gauges["SYSTEM_MEMORY_USED"].values == [2048]
        assert gauges["SYSTEM_MEMORY_AVAILABLE"].values == [4096]

        assert gauges["PROCESS_CPU"].values == []
        assert gauges["PROCESS_MEMORY_RSS"].values == []
        assert gauges["PROCESS_MEMORY_PERCENT"].values == []
        assert gauges["PROCESS_THREADS"].values == []
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_publisher_handles_missing_samples_and_empty_sections(monkeypatch):
    gauges = install_recording_gauges(monkeypatch)

    monitor = ControlledResourceMonitor([
        None,
        {},
        {"system": {}, "processes": {}},
    ])

    task = asyncio.create_task(
        main_module._publish_resource_metrics(monitor)
    )

    try:
        for _ in range(3):
            await wait_for_sample_request(monitor)

        assert all(gauge.values == [] for gauge in gauges.values())
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_publisher_continues_processing_new_samples(monkeypatch):
    gauges = install_recording_gauges(monkeypatch)

    first_sample = {
        "system": {"cpu_percent": 10.0},
        "processes": {},
    }
    second_sample = {
        "system": {"cpu_percent": 30.0},
        "processes": {},
    }

    monitor = ControlledResourceMonitor([
        first_sample,
        second_sample,
    ])

    task = asyncio.create_task(
        main_module._publish_resource_metrics(monitor)
    )

    try:
        await wait_for_sample_request(monitor)
        assert gauges["SYSTEM_CPU"].values == [10.0]

        await wait_for_sample_request(monitor)
        assert gauges["SYSTEM_CPU"].values == [10.0, 30.0]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
