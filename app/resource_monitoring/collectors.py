from __future__ import annotations

from typing import Any

import psutil

from .process_registry import RegisteredProcess


class SystemCollector:
    """Collects system-wide operating system metrics."""

    def prepare(self) -> None:
        psutil.cpu_percent(interval=None)

    def collect(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "cpu_percent": None,
            "memory_percent": None,
            "memory_available_bytes": None,
            "memory_used_bytes": None,
            "errors": [],
        }

        try:
            result["cpu_percent"] = psutil.cpu_percent(interval=None)
        except (psutil.Error, OSError) as exc:
            result["errors"].append(
                f"cpu_percent: {type(exc).__name__}"
            )

        try:
            memory = psutil.virtual_memory()
            result["memory_percent"] = float(memory.percent)
            result["memory_available_bytes"] = float(memory.available)
            result["memory_used_bytes"] = float(memory.used)
        except (psutil.Error, OSError) as exc:
            result["errors"].append(
                f"memory: {type(exc).__name__}"
            )

        return result

class ProcessCollector:
    """Collects metrics for an individual registered process."""

    def collect(
        self,
        registered: RegisteredProcess,
    ) -> dict[str, Any]:
        process = registered.process
        identity = registered.identity

        result: dict[str, Any] = {
            "identity": identity.to_dict(),
            "status": "unavailable",
            "cpu_percent": None,
            "rss_bytes": None,
            "memory_percent": None,
            "threads": None,
            "errors": [],
        }

        if process is None:
            if registered.registration_error:
                result["errors"].append(
                    registered.registration_error
                )
            return result

        try:
            with process.oneshot():
                if not process.is_running():
                    result["status"] = "stopped"
                    return result

                current_create_time = process.create_time()

                if (
                    identity.create_time is not None
                    and abs(current_create_time - identity.create_time) > 0.001
                ):
                    result["status"] = "pid_reused"
                    return result

                result["status"] = process.status()

                try:
                    result["cpu_percent"] = process.cpu_percent(
                        interval=None
                    )
                except (psutil.Error, OSError) as exc:
                    result["errors"].append(
                        f"cpu_percent: {type(exc).__name__}"
                    )

                try:
                    memory = process.memory_info()
                    result["rss_bytes"] = float(memory.rss)
                except (psutil.Error, OSError) as exc:
                    result["errors"].append(
                        f"memory_info: {type(exc).__name__}"
                    )

                try:
                    result["memory_percent"] = process.memory_percent()
                except (psutil.Error, OSError) as exc:
                    result["errors"].append(
                        f"memory_percent: {type(exc).__name__}"
                    )

                try:
                    result["threads"] = process.num_threads()
                except (psutil.Error, OSError) as exc:
                    result["errors"].append(
                        f"threads: {type(exc).__name__}"
                    )

        except psutil.NoSuchProcess:
            result["status"] = "stopped"
        except psutil.AccessDenied:
            result["status"] = "inaccessible"
            result["errors"].append("AccessDenied")
        except (psutil.Error, OSError) as exc:
            result["status"] = "unavailable"
            result["errors"].append(type(exc).__name__)

        return result
