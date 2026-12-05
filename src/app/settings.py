"""Explicit settings for a single local inference worker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    root: Path
    profile: str = "demo"
    queue_limit: int = 3
    deadline_s: float = 10
    max_tokens: int = 128
    verify_weights: bool = True

    def __post_init__(self) -> None:
        if self.profile not in {"demo", "full"}:
            raise ValueError("UNIASSIST_PROFILE must be demo or full")
        if not 0 <= self.queue_limit <= 64:
            raise ValueError("Queue limit must be between 0 and 64")
        if not 0 < self.deadline_s <= 60 or not 1 <= self.max_tokens <= 256:
            raise ValueError("Invalid deadline/token limit")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            root=Path(os.environ.get("UNIASSIST_ROOT", Path(__file__).resolve().parents[2])),
            profile=os.environ.get("UNIASSIST_PROFILE", "demo"),
            queue_limit=int(os.environ.get("UNIASSIST_QUEUE_LIMIT", "3")),
            deadline_s=float(os.environ.get("UNIASSIST_DEADLINE_S", "10")),
            max_tokens=int(os.environ.get("UNIASSIST_MAX_TOKENS", "128")),
            verify_weights=os.environ.get("UNIASSIST_VERIFY_WEIGHTS", "1") != "0",
        )
