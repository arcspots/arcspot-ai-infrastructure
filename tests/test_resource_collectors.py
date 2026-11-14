from unittest.mock import MagicMock

import psutil
import pytest

from app.resource_monitoring.collectors import (
    ProcessCollector,
    SystemCollector,
)
from app.resource_monitoring.models import ProcessIdentity
from app.resource_monitoring.process_registry import RegisteredProcess


def make_registered_process(
    process=None,
    *,
    create_time=100.0,
    registration_error=None,
):
    identity = ProcessIdentity(
        label="test_worker",
        pid=1234,
        name="worker.exe",
        create_time=create_time,
    )

    return RegisteredProcess(
        identity=identity,
        process=process,
        registration_error=registration_error,
    )


def make_running_process():
    process = MagicMock()
    process.oneshot.return_value.__enter__.return_value = None
    process.oneshot.return_value.__exit__.return_value = None

    process.is_running.return_value = True
    process.create_time.return_value = 100.0
    process.status.return_value = psutil.STATUS_RUNNING
    process.cpu_percent.return_value = 12.5
    process.memory_info.return_value = MagicMock(rss=1024 * 1024)
    process.memory_percent.return_value = 2.5
    process.num_threads.return_value = 8

    return process


def test_system_collector_prepare_initializes_cpu_counter(monkeypatch):
    cpu_percent = MagicMock(return_value=0.0)
    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.cpu_percent",
        cpu_percent,
    )

    SystemCollector().prepare()

    cpu_percent.assert_called_once_with(interval=None)


def test_system_collector_collects_all_system_metrics(monkeypatch):
    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.cpu_percent",
        lambda interval=None: 25.0,
    )
    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.virtual_memory",
        lambda: MagicMock(
            percent=60.0,
            available=4 * 1024**3,
            used=3 * 1024**3,
        ),
    )

    result = SystemCollector().collect()

    assert result == {
        "cpu_percent": 25.0,
        "memory_percent": 60.0,
        "memory_available_bytes": float(4 * 1024**3),
        "memory_used_bytes": float(3 * 1024**3),
        "errors": [],
    }


def test_system_collector_keeps_memory_when_cpu_collection_fails(monkeypatch):
    def fail_cpu(interval=None):
        raise psutil.Error("CPU unavailable")

    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.cpu_percent",
        fail_cpu,
    )
    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.virtual_memory",
        lambda: MagicMock(
            percent=45.0,
            available=2048.0,
            used=4096.0,
        ),
    )

    result = SystemCollector().collect()

    assert result["cpu_percent"] is None
    assert result["memory_percent"] == 45.0
    assert result["memory_available_bytes"] == 2048.0
    assert result["memory_used_bytes"] == 4096.0
    assert result["errors"] == ["cpu_percent: Error"]


def test_system_collector_keeps_cpu_when_memory_collection_fails(monkeypatch):
    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.cpu_percent",
        lambda interval=None: 33.0,
    )

    def fail_memory():
        raise OSError("Memory unavailable")

    monkeypatch.setattr(
        "app.resource_monitoring.collectors.psutil.virtual_memory",
        fail_memory,
    )

    result = SystemCollector().collect()

    assert result["cpu_percent"] == 33.0
    assert result["memory_percent"] is None
    assert result["memory_available_bytes"] is None
    assert result["memory_used_bytes"] is None
    assert result["errors"] == ["memory: OSError"]


def test_process_collector_returns_registration_error_without_process():
    registered = make_registered_process(
        registration_error="NoSuchProcess"
    )

    result = ProcessCollector().collect(registered)

    assert result["status"] == "unavailable"
    assert result["errors"] == ["NoSuchProcess"]
    assert result["cpu_percent"] is None
    assert result["rss_bytes"] is None


def test_process_collector_returns_unavailable_without_registration_error():
    registered = make_registered_process()

    result = ProcessCollector().collect(registered)

    assert result["status"] == "unavailable"
    assert result["errors"] == []


def test_process_collector_collects_all_metrics():
    process = make_running_process()
    registered = make_registered_process(process)

    result = ProcessCollector().collect(registered)

    assert result["status"] == psutil.STATUS_RUNNING
    assert result["cpu_percent"] == 12.5
    assert result["rss_bytes"] == float(1024 * 1024)
    assert result["memory_percent"] == 2.5
    assert result["threads"] == 8
    assert result["errors"] == []
    process.oneshot.assert_called_once()


def test_process_collector_detects_stopped_process():
    process = make_running_process()
    process.is_running.return_value = False

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == "stopped"
    assert result["cpu_percent"] is None
    process.create_time.assert_not_called()


def test_process_collector_detects_pid_reuse():
    process = make_running_process()
    process.create_time.return_value = 200.0

    result = ProcessCollector().collect(
        make_registered_process(process, create_time=100.0)
    )

    assert result["status"] == "pid_reused"
    assert result["cpu_percent"] is None
    process.status.assert_not_called()


def test_process_collector_accepts_create_time_difference_within_tolerance():
    process = make_running_process()
    process.create_time.return_value = 100.0005

    result = ProcessCollector().collect(
        make_registered_process(process, create_time=100.0)
    )

    assert result["status"] == psutil.STATUS_RUNNING
    assert result["cpu_percent"] == 12.5


def test_process_collector_handles_cpu_metric_failure():
    process = make_running_process()
    process.cpu_percent.side_effect = psutil.AccessDenied(1234)

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == psutil.STATUS_RUNNING
    assert result["cpu_percent"] is None
    assert result["rss_bytes"] == float(1024 * 1024)
    assert result["errors"] == ["cpu_percent: AccessDenied"]


def test_process_collector_handles_memory_info_failure():
    process = make_running_process()
    process.memory_info.side_effect = psutil.NoSuchProcess(1234)

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["rss_bytes"] is None
    assert result["memory_percent"] == 2.5
    assert result["threads"] == 8
    assert result["errors"] == ["memory_info: NoSuchProcess"]


def test_process_collector_handles_memory_percent_failure():
    process = make_running_process()
    process.memory_percent.side_effect = OSError("Memory unavailable")

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["rss_bytes"] == float(1024 * 1024)
    assert result["memory_percent"] is None
    assert result["threads"] == 8
    assert result["errors"] == ["memory_percent: OSError"]


def test_process_collector_handles_threads_failure():
    process = make_running_process()
    process.num_threads.side_effect = psutil.Error("Thread query failed")

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["threads"] is None
    assert result["cpu_percent"] == 12.5
    assert result["errors"] == ["threads: Error"]


def test_process_collector_collects_multiple_independent_metric_errors():
    process = make_running_process()
    process.cpu_percent.side_effect = psutil.AccessDenied(1234)
    process.memory_info.side_effect = OSError("RSS unavailable")
    process.memory_percent.side_effect = psutil.Error("Memory unavailable")
    process.num_threads.side_effect = psutil.NoSuchProcess(1234)

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == psutil.STATUS_RUNNING
    assert result["cpu_percent"] is None
    assert result["rss_bytes"] is None
    assert result["memory_percent"] is None
    assert result["threads"] is None
    assert result["errors"] == [
        "cpu_percent: AccessDenied",
        "memory_info: OSError",
        "memory_percent: Error",
        "threads: NoSuchProcess",
    ]


def test_process_collector_handles_process_disappearing_during_collection():
    process = make_running_process()
    process.is_running.side_effect = psutil.NoSuchProcess(1234)

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == "stopped"
    assert result["errors"] == []


def test_process_collector_handles_access_denied_outside_metric_collection():
    process = make_running_process()
    process.create_time.side_effect = psutil.AccessDenied(1234)

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == "inaccessible"
    assert result["errors"] == ["AccessDenied"]


def test_process_collector_handles_general_psutil_error():
    process = make_running_process()
    process.status.side_effect = psutil.Error("Process query failed")

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == "unavailable"
    assert result["errors"] == ["Error"]


def test_process_collector_handles_os_error_outside_metric_collection():
    process = make_running_process()
    process.create_time.side_effect = OSError("Process unavailable")

    result = ProcessCollector().collect(
        make_registered_process(process)
    )

    assert result["status"] == "unavailable"
    assert result["errors"] == ["OSError"]


def test_process_collector_preserves_identity_in_result():
    registered = make_registered_process(None)

    result = ProcessCollector().collect(registered)

    assert result["identity"] == {
        "label": "test_worker",
        "pid": 1234,
        "name": "worker.exe",
        "create_time": 100.0,
    }
