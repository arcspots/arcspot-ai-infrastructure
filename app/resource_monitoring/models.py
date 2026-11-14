from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProcessIdentity:
    label: str
    pid: int
    name: str | None
    create_time: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "pid": self.pid,
            "name": self.name,
            "create_time": self.create_time,
        }
