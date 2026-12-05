"""One real inference thread, bounded admission and cooperative cancellation."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from app.contracts import AskResponse, Backend, Control, DeadlineExceededError
from app.settings import Settings

LOGGER = logging.getLogger("uniassist")


class ServiceError(Exception):
    def __init__(self, status: int, reason: str):
        self.status, self.reason = status, reason


@dataclass
class Job:
    question: str
    request_id: str
    received: float
    control: Control
    result: asyncio.Future[AskResponse]


class Service:
    def __init__(self, settings: Settings, factory: Callable[[], Backend]):
        self.settings, self.factory = settings, factory
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uniassist-model")
        self.jobs: asyncio.Queue[Job] = asyncio.Queue()
        self.occupied = self.active = self.completed = self.cancelled = 0
        self.generated = 0
        self.ready = self.closing = False
        self.failure: str | None = None
        self.backend: Backend | None = None
        self.current: Job | None = None
        self.active_started = 0.0
        self.startup_s = 0.0
        self.http_counts: Counter[str] = Counter()
        self.outcomes: Counter[str] = Counter()
        self.max_occupied = 0
        self.loader: asyncio.Task[None] | None = None
        self.pump: asyncio.Task[None] | None = None

    def start(self) -> None:
        self.loader = asyncio.create_task(self._load())

    async def _load(self) -> None:
        started = time.monotonic()
        try:
            self.backend = await asyncio.get_running_loop().run_in_executor(
                self.executor, self.factory
            )
            self.startup_s = time.monotonic() - started
            if not self.closing:
                self.ready = True
                self.pump = asyncio.create_task(self._work())
        except Exception as error:
            self.failure = type(error).__name__
            LOGGER.error("Model startup failed: %s", self.failure)

    def is_ready(self) -> bool:
        stalled = (
            self.active and time.monotonic() - self.active_started > self.settings.deadline_s + 5
        )
        return self.ready and not self.closing and not stalled

    async def submit(self, question: str, request_id: str, received: float) -> AskResponse:
        if not self.is_ready():
            raise ServiceError(503, "not_ready")
        if self.occupied >= self.settings.queue_limit + 1:
            raise ServiceError(429, "queue_full")
        future: asyncio.Future[AskResponse] = asyncio.get_running_loop().create_future()
        job = Job(
            question, request_id, received, Control(received + self.settings.deadline_s), future
        )
        # No await between capacity check and admission: atomic on this event loop.
        self.occupied += 1
        self.max_occupied = max(self.max_occupied, self.occupied)
        self.jobs.put_nowait(job)
        try:
            return await asyncio.wait_for(
                asyncio.shield(future), max(0, job.control.deadline - time.monotonic())
            )
        except TimeoutError as error:
            job.control.cancelled.set()
            future.cancel()
            raise ServiceError(504, "deadline_exceeded") from error
        except asyncio.CancelledError:
            job.control.cancelled.set()
            future.cancel()
            raise

    async def _work(self) -> None:
        while True:
            job = await self.jobs.get()
            try:
                if job.result.done():
                    self.cancelled += 1
                    continue
                if not self.ready or self.backend is None:
                    job.result.set_exception(ServiceError(503, "worker_unavailable"))
                    continue
                job.control.check()
                self.current, self.active = job, 1
                self.active_started = time.monotonic()
                queued_ms = (self.active_started - job.received) * 1000
                result = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.backend.infer, job.question, job.control
                )
                job.control.check()
                self.completed += 1
                self.generated += int(result.generated_tokens > 0)
                self.outcomes[result.action + ":" + result.reason] += 1
                result.request_id = job.request_id
                result.timings_ms["queue"] = queued_ms
                result.timings_ms["server_total"] = (time.monotonic() - job.received) * 1000
                if not job.result.done():
                    job.result.set_result(result)
            except DeadlineExceededError:
                self.cancelled += 1
                if not job.result.done():
                    job.result.set_exception(ServiceError(504, "deadline_exceeded"))
            except Exception as error:
                self.ready, self.failure = False, type(error).__name__
                LOGGER.error("Inference worker failed: %s", self.failure)
                if not job.result.done():
                    job.result.set_exception(ServiceError(503, "worker_failed"))
            finally:
                # Retain this slot until the underlying thread has actually returned.
                self.current, self.active = None, 0
                self.occupied -= 1
                self.jobs.task_done()

    def metrics(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready(),
            "active": self.active,
            "waiting": max(0, self.occupied - self.active),
            "occupied": self.occupied,
            "capacity": self.settings.queue_limit + 1,
            "max_occupied": self.max_occupied,
            "completed_inferences": self.completed,
            "completed_generations": self.generated,
            "cancelled_jobs": self.cancelled,
            "http_counts": dict(self.http_counts),
            "outcomes": dict(self.outcomes),
            "startup_s": self.startup_s,
            "startup_failure": self.failure,
            "version": self.backend.version if self.backend else None,
            "profile": self.settings.profile,
            "deadline_s": self.settings.deadline_s,
            "max_tokens": self.settings.max_tokens,
        }

    async def close(self) -> None:
        self.closing, self.ready = True, False
        if self.current:
            self.current.control.cancelled.set()
        while not self.jobs.empty():
            job = self.jobs.get_nowait()
            job.control.cancelled.set()
            if not job.result.done():
                job.result.set_exception(ServiceError(503, "shutting_down"))
            self.occupied -= 1
            self.jobs.task_done()
        if self.loader and not self.loader.done():
            self.loader.cancel()
        if self.pump:
            try:
                await asyncio.wait_for(self.jobs.join(), self.settings.deadline_s + 5)
            except TimeoutError:
                LOGGER.error("Worker did not stop within shutdown grace period")
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
        self.executor.shutdown(wait=False, cancel_futures=True)
