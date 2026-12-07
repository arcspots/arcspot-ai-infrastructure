from unittest.mock import MagicMock

import psutil
import pytest

from app.resource_monitoring.process_registry import ProcessRegistry


def make_process(name="worker.exe", create_time=100.0):
    process = MagicMock()
    process.name.return_value = name
    process.create_time.return_value = create_time
    return process


def test_register_preserves_process_identity(monkeypatch):
    process = make_process()
    monkeypatch.setattr(
        "app.resource_monitoring.process_registry.psutil.Process",
        lambda pid: process,
    )
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {}

    registry.register("worker", 1234)

    items = dict(registry.items())
    registered = items["worker"]

    assert registered.identity.label == "worker"
    assert registered.identity.pid == 1234
    assert registered.identity.name == "worker.exe"
    assert registered.identity.create_time == 100.0
    assert registered.process is process
    assert registered.registration_error is None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (psutil.NoSuchProcess(1234), "NoSuchProcess"),
        (psutil.AccessDenied(1234), "AccessDenied"),
        (psutil.Error("unavailable"), "Error"),
        (OSError("unavailable"), "OSError"),
    ],
)
def test_register_preserves_process_when_psutil_fails(
    monkeypatch, error, expected
):
    def fail_process(pid):
        raise error

    monkeypatch.setattr(
        "app.resource_monitoring.process_registry.psutil.Process",
        fail_process,
    )
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {}

    registry.register("worker", 1234)

    registered = dict(registry.items())["worker"]

    assert registered.identity.pid == 1234
    assert registered.identity.name is None
    assert registered.identity.create_time is None
    assert registered.process is None
    assert registered.registration_error == expected


@pytest.mark.parametrize("label", ["", " ", "\t"])
def test_register_rejects_empty_label(label):
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {}

    with pytest.raises(ValueError, match="label cannot be empty"):
        registry.register(label, 1234)


def test_register_rejects_duplicate_label():
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {"worker": MagicMock()}

    with pytest.raises(ValueError, match="already registered"):
        registry.register("worker", 1234)


@pytest.mark.parametrize("pid", [0, -1, True, False, 1.5, "1234", None])
def test_register_rejects_invalid_pid(pid):
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {}

    with pytest.raises(ValueError, match="Invalid PID"):
        registry.register("worker", pid)


def test_constructor_rejects_reserved_benchmark_client_label():
    with pytest.raises(ValueError, match="reserved"):
        ProcessRegistry({"benchmark_client": 1234})


def test_constructor_registers_benchmark_client(monkeypatch):
    process = make_process(name="python.exe")
    process.pid = 4321

    def fake_process(pid=None):
        if pid is None:
            return process
        assert pid == 4321
        return process

    monkeypatch.setattr(
        "app.resource_monitoring.process_registry.psutil.Process",
        fake_process,
    )

    registry = ProcessRegistry()

    registered = dict(registry.items())["benchmark_client"]

    assert registered.identity.pid == 4321
    assert registered.identity.name == "python.exe"
    assert registered.process is process


@pytest.mark.parametrize("error", [psutil.Error("cpu"), OSError("cpu")])
def test_prepare_cpu_baselines_swallows_process_metric_errors(error):
    failing_process = MagicMock()
    failing_process.cpu_percent.side_effect = error

    healthy_process = MagicMock()

    registry = ProcessRegistry.__new__(ProcessRegistry)
    registry._processes = {
        "failing": MagicMock(process=failing_process),
        "healthy": MagicMock(process=healthy_process),
        "unavailable": MagicMock(process=None),
    }

    registry.prepare_cpu_baselines()

    failing_process.cpu_percent.assert_called_once_with(interval=None)
    healthy_process.cpu_percent.assert_called_once_with(interval=None)


def test_items_returns_immutable_snapshot_of_registrations():
    registry = ProcessRegistry.__new__(ProcessRegistry)
    registered = MagicMock()
    registry._processes = {"worker": registered}

    snapshot = registry.items()
    registry._processes["other"] = MagicMock()

    assert snapshot == (("worker", registered),)
    assert isinstance(snapshot, tuple)
