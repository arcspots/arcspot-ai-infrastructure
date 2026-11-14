import asyncio

import pytest

from app.resource_monitor import ResourceMonitor


@pytest.mark.asyncio
async def test_monitor_collects_system_and_process_metrics():
    monitor = ResourceMonitor(interval_seconds=0.01)

    await monitor.start()
    await asyncio.sleep(0.06)
    result = await monitor.stop()

    assert result["monitor"] == "psutil"
    assert result["sample_count"] >= 1
    assert result["duration_seconds"] > 0
    assert result["sampling_errors"] == 0

    metrics = result["metrics"]

    assert metrics["system_cpu_percent"]["count"] >= 1
    assert metrics["process_cpu_percent"]["count"] >= 1
    assert metrics["system_memory_percent"]["count"] >= 1
    assert metrics["process_rss_bytes"]["count"] >= 1

    assert metrics["system_memory_percent"]["min"] >= 0
    assert metrics["system_memory_percent"]["max"] <= 100
    assert metrics["process_rss_bytes"]["mean"] > 0


@pytest.mark.asyncio
async def test_monitor_can_be_stopped_without_samples():
    monitor = ResourceMonitor(interval_seconds=10)

    await monitor.start()
    result = await monitor.stop()

    assert result["sample_count"] == 0
    assert result["metrics"]["system_cpu_percent"]["mean"] is None


@pytest.mark.asyncio
async def test_monitor_rejects_double_start():
    monitor = ResourceMonitor(interval_seconds=0.01)

    await monitor.start()

    with pytest.raises(RuntimeError, match="already running"):
        await monitor.start()

    await monitor.stop()


def test_monitor_rejects_invalid_interval():
    with pytest.raises(ValueError, match="greater than zero"):
        ResourceMonitor(interval_seconds=0)

@pytest.mark.asyncio
async def test_monitor_keeps_running_when_target_pid_does_not_exist():
    monitor = ResourceMonitor(
        interval_seconds=0.01,
        process_targets={"missing_worker": 99999999},
    )

    await monitor.start()
    await asyncio.sleep(0.04)
    result = await monitor.stop()

    assert result["sample_count"] >= 1
    assert result["sampling_errors"] == 0

    missing = result["processes"]["missing_worker"]

    assert missing["identity"]["pid"] == 99999999
    assert missing["sample_status_counts"]["unavailable"] >= 1
    assert missing["metrics"]["rss_bytes"]["count"] == 0


@pytest.mark.asyncio
async def test_monitor_collects_independent_process_metrics():
    import os

    monitor = ResourceMonitor(
        interval_seconds=0.01,
        process_targets={"test_process": os.getpid()},
    )

    await monitor.start()
    await asyncio.sleep(0.04)
    result = await monitor.stop()

    process = result["processes"]["test_process"]

    assert process["identity"]["pid"] == os.getpid()
    assert process["identity"]["name"]
    assert process["metrics"]["rss_bytes"]["mean"] > 0
    assert process["metrics"]["threads"]["mean"] >= 1


def test_monitor_rejects_reserved_process_label():
    with pytest.raises(ValueError, match="reserved"):
        ResourceMonitor(
            process_targets={"benchmark_client": 1234}
        )


def test_monitor_rejects_non_positive_process_pid():
    with pytest.raises(ValueError, match="Invalid PID"):
        ResourceMonitor(
            process_targets={"gateway": 0}
        )


def test_latest_sample_returns_none_before_first_sample():
    monitor = ResourceMonitor(interval_seconds=10)

    assert monitor.latest_sample() is None


@pytest.mark.asyncio
async def test_latest_sample_returns_latest_sample_and_deep_copy():
    monitor = ResourceMonitor(interval_seconds=0.01)

    await monitor.start()

    try:
        await asyncio.sleep(0.05)

        first_sample = monitor.latest_sample()

        assert first_sample is not None
        assert "timestamp" in first_sample
        assert "system" in first_sample
        assert "processes" in first_sample

        await asyncio.sleep(0.03)

        latest_sample = monitor.latest_sample()

        assert latest_sample is not None
        assert latest_sample["timestamp"] >= first_sample["timestamp"]

        latest_sample["system"]["cpu_percent"] = -999

        fresh_sample = monitor.latest_sample()

        assert fresh_sample is not None
        assert fresh_sample["system"]["cpu_percent"] != -999

    finally:
        await monitor.stop()

@pytest.mark.asyncio
async def test_monitor_aggregates_system_metric_errors(monkeypatch):
    monitor = ResourceMonitor(interval_seconds=0.01)

    def collect_with_errors():
        return {
            "cpu_percent": None,
            "memory_percent": 50.0,
            "memory_available_bytes": 1024.0,
            "memory_used_bytes": 2048.0,
            "errors": [
                "cpu_percent: Error",
                "memory: OSError",
            ],
        }

    monkeypatch.setattr(
        monitor._system_collector,
        "collect",
        collect_with_errors,
    )

    await monitor.start()
    await asyncio.sleep(0.05)
    result = await monitor.stop()

    assert result["sample_count"] >= 1
    assert result["sampling_errors"] == 0

    assert result["system_sampling_errors"] == (
        result["sample_count"] * 2
    )

    assert result["system_error_counts"] == {
        "cpu_percent: Error": result["sample_count"],
        "memory: OSError": result["sample_count"],
    }

    assert result["system"]["memory_percent"]["count"] == (
        result["sample_count"]
    )
