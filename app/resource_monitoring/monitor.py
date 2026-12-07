from __future__ import annotations

import asyncio
import statistics
import time
from typing import Any

from .collectors import ProcessCollector, SystemCollector
from .process_registry import ProcessRegistry


class ResourceMonitor:
    """Coordinates asynchronous system and process resource collection."""

    def __init__(
        self,
        interval_seconds: float = 1.0,
        process_targets: dict[str, int] | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")

        self.interval_seconds = interval_seconds
        self._registry = ProcessRegistry(process_targets)
        self._system_collector = SystemCollector()
        self._process_collector = ProcessCollector()

        self._samples: list[dict[str, Any]] = []
        self._errors = 0
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._started_at: float | None = None
        self._stopped_at: float | None = None

    async def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("ResourceMonitor is already running")

        self._samples.clear()
        self._errors = 0
        self._stop_event.clear()

        await asyncio.to_thread(self._system_collector.prepare)
        await asyncio.to_thread(self._registry.prepare_cpu_baselines)

        self._started_at = time.perf_counter()
        self._stopped_at = None
        self._task = asyncio.create_task(
            self._sampling_loop(),
            name="arcspot-resource-monitor",
        )

    async def stop(self) -> dict[str, Any]:
        if self._task is None:
            return self.snapshot()

        self._stop_event.set()
        task = self._task

        try:
            await asyncio.shield(task)
        finally:
            # Preserve the task reference when the caller is cancelled.
            # A later stop() call can then await the same sampling task.
            if task.done() and self._task is task:
                self._task = None
                self._stopped_at = time.perf_counter()

        return self.snapshot()

    async def _sampling_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.interval_seconds,
                )
                break
            except asyncio.TimeoutError:
                try:
                    sample = await asyncio.to_thread(
                        self._collect_sample_sync
                    )
                    self._samples.append(sample)
                except Exception:
                    self._errors += 1

    def _collect_sample_sync(self) -> dict[str, Any]:
        system = self._system_collector.collect()
        processes: dict[str, Any] = {}

        for label, registered in self._registry.items():
            processes[label] = self._process_collector.collect(registered)

        return {
            "timestamp": time.time(),
            "system": system,
            "processes": processes,
        }

    @staticmethod
    def _statistics(
        values: list[float],
    ) -> dict[str, float | int | None]:
        return {
            "count": len(values),
            "min": min(values) if values else None,
            "mean": statistics.mean(values) if values else None,
            "max": max(values) if values else None,
        }

    def latest_sample(self) -> dict[str, Any] | None:
        """Returns a copy of the latest sample."""
        if not self._samples:
            return None

        import copy

        return copy.deepcopy(self._samples[-1])
    def snapshot(self) -> dict[str, Any]:
        system_metrics = (
            "cpu_percent",
            "memory_percent",
            "memory_available_bytes",
            "memory_used_bytes",
        )

        system_aggregated: dict[str, Any] = {}
        for metric in system_metrics:
            values = [
                sample["system"][metric]
                for sample in self._samples
                if sample["system"][metric] is not None
            ]
            system_aggregated[metric] = self._statistics(values)

        # Aggregate individual system metric collection failures.
        system_error_counts: dict[str, int] = {}

        for sample in self._samples:
            for error in sample["system"].get("errors", []):
                system_error_counts[error] = (
                    system_error_counts.get(error, 0) + 1
                )

        system_sampling_errors = sum(system_error_counts.values())

        process_results: dict[str, Any] = {}

        for label, registered in self._registry.items():
            metric_names = (
                "cpu_percent",
                "rss_bytes",
                "memory_percent",
                "threads",
            )

            aggregated: dict[str, Any] = {}
            statuses: dict[str, int] = {}
            process_errors = 0

            for sample in self._samples:
                process_sample = sample["processes"][label]
                status = process_sample["status"]
                statuses[status] = statuses.get(status, 0) + 1
                process_errors += len(process_sample["errors"])

            for metric in metric_names:
                values = [
                    sample["processes"][label][metric]
                    for sample in self._samples
                    if sample["processes"][label][metric] is not None
                ]
                aggregated[metric] = self._statistics(values)

            process_results[label] = {
                "identity": registered.identity.to_dict(),
                "sample_status_counts": statuses,
                "sampling_errors": process_errors,
                "metrics": aggregated,
            }

        duration = None
        if self._started_at is not None:
            end = self._stopped_at or time.perf_counter()
            duration = max(0.0, end - self._started_at)

        benchmark_metrics = process_results["benchmark_client"]["metrics"]

        # Preserve the legacy contract while exposing the v2 structure.
        legacy_metrics = {
            "system_cpu_percent": system_aggregated["cpu_percent"],
            "process_cpu_percent": benchmark_metrics["cpu_percent"],
            "system_memory_percent": system_aggregated["memory_percent"],
            "process_rss_bytes": benchmark_metrics["rss_bytes"],
        }

        return {
            "monitor": "psutil",
            "schema_version": "2.0",
            "metrics": legacy_metrics,
            "scope": {
                "system": "host operating system",
                "process": "benchmark Python process",
                "processes": list(process_results),
            },
            "sampling_interval_seconds": self.interval_seconds,
            "duration_seconds": duration,
            "sample_count": len(self._samples),
            "sampling_errors": self._errors,
            "system_sampling_errors": system_sampling_errors,
            "system_error_counts": system_error_counts,
            "system": system_aggregated,
            "processes": process_results,
        }
