"""Typed HTTP and worker contracts, independent of neural libraries."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=2000)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3 or any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("Question must contain at least three printable characters")
        return value


class Source(BaseModel):
    number: int
    url: str
    title: str
    excerpt: str


class AskResponse(BaseModel):
    request_id: str
    action: Literal["answer", "escalate"]
    reason: str
    answer: str | None = None
    draft_answer: str | None = None
    sources: list[Source] = Field(default_factory=list)
    confidence: float | None = None
    version: str
    profile: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int = 0
    generated_tokens: int = 0
    truncated: bool = False
    mlx_peak_gb: float = 0


class DeadlineExceededError(Exception):
    """Cooperative worker deadline or cancellation."""


@dataclass
class Control:
    deadline: float
    cancelled: threading.Event = field(default_factory=threading.Event)

    def check(self) -> None:
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise DeadlineExceededError


class Backend(Protocol):
    version: str
    profile: str

    def infer(self, question: str, control: Control) -> AskResponse: ...
