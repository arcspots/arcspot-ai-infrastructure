from __future__ import annotations

from dataclasses import dataclass

import psutil

from .models import ProcessIdentity


@dataclass
class RegisteredProcess:
    identity: ProcessIdentity
    process: psutil.Process | None
    registration_error: str | None = None


class ProcessRegistry:
    """Mantém referências estáveis sem deixar um PID inválido abortar a coleta."""

    def __init__(self, targets: dict[str, int] | None = None) -> None:
        self._processes: dict[str, RegisteredProcess] = {}

        configured = dict(targets or {})
        if "benchmark_client" in configured:
            raise ValueError(
                "'benchmark_client' is reserved for the benchmark process"
            )

        configured["benchmark_client"] = psutil.Process().pid

        for label, pid in configured.items():
            self.register(label, pid)

    def register(self, label: str, pid: int) -> None:
        if not label or not label.strip():
            raise ValueError("Process label cannot be empty")

        if label in self._processes:
            raise ValueError(f"Process label already registered: {label}")

        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            raise ValueError(f"Invalid PID for process '{label}'")

        process = None
        name = None
        create_time = None
        registration_error = None

        try:
            process = psutil.Process(pid)
            name = process.name()
            create_time = process.create_time()
        except psutil.NoSuchProcess:
            registration_error = "NoSuchProcess"
        except psutil.AccessDenied:
            registration_error = "AccessDenied"
        except (psutil.Error, OSError) as exc:
            registration_error = type(exc).__name__

        identity = ProcessIdentity(
            label=label,
            pid=pid,
            name=name,
            create_time=create_time,
        )

        self._processes[label] = RegisteredProcess(
            identity=identity,
            process=process,
            registration_error=registration_error,
        )

    def prepare_cpu_baselines(self) -> None:
        for registered in self._processes.values():
            if registered.process is None:
                continue

            try:
                registered.process.cpu_percent(interval=None)
            except (psutil.Error, OSError):
                pass

    def items(self) -> tuple[tuple[str, RegisteredProcess], ...]:
        return tuple(self._processes.items())
