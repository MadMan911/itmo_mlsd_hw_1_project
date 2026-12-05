"""Local operator-preview API. Start with uvicorn app.api:create_app --factory."""

from __future__ import annotations

import asyncio
import resource
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import psutil  # type: ignore[import-untyped]
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.contracts import AskRequest, AskResponse, Backend
from app.service import Service, ServiceError
from app.settings import Settings


class RequestLimits:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        request_id = str(uuid.uuid4())
        scope.setdefault("state", {}).update(received=started, request_id=request_id)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > 16384:
                scope["app"].state.service.http_counts["413"] += 1
                response = JSONResponse(
                    {"request_id": request_id, "reason": "body_too_large"},
                    status_code=413,
                    headers={"X-Request-ID": request_id},
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
                service: Service = scope["app"].state.service
                if scope["path"] == "/v1/ask":
                    service.http_counts[str(message["status"])] += 1
            await send(message)

        await self.app(scope, replay, with_headers)


def create_app(
    settings: Settings | None = None, backend_factory: Callable[[], Backend] | None = None
) -> FastAPI:
    config = settings or Settings.from_env()

    def real_backend() -> Backend:
        from app.inference import NeuralBackend

        return NeuralBackend(config)

    service = Service(config, backend_factory or real_backend)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.start()
        try:
            yield
        finally:
            await service.close()

    app = FastAPI(
        title="UniAssist: локальный прототип для оператора",
        version="0.4.0",
        description="Настоящий ML-инференс; draft_answer — непроверенный черновик. "
        "Качество для живого пилота не подтверждено.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.add_middleware(RequestLimits)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, _: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"request_id": request.state.request_id, "reason": "invalid_request"}, status_code=422
        )

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def ready() -> JSONResponse:
        return JSONResponse(
            {
                "ready": service.is_ready(),
                "failure": service.failure,
                "version": service.backend.version if service.backend else None,
                "profile": config.profile,
            },
            status_code=200 if service.is_ready() else 503,
        )

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            **service.metrics(),
            "rss_bytes": psutil.Process().memory_info().rss,
            "rss_peak_bytes": peak if sys.platform == "darwin" else peak * 1024,
        }

    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        responses={
            422: {"description": "Invalid input"},
            429: {"description": "Queue full"},
            503: {"description": "Not ready"},
            504: {"description": "Deadline"},
        },
    )
    async def ask(data: AskRequest, request: Request) -> AskResponse | JSONResponse:
        async def watch_disconnect() -> None:
            while True:
                if (await request.receive())["type"] == "http.disconnect":
                    return

        call = asyncio.create_task(
            service.submit(data.question, request.state.request_id, request.state.received)
        )
        disconnected = asyncio.create_task(watch_disconnect())
        try:
            done, _ = await asyncio.wait({call, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if disconnected in done and not call.done():
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
                return JSONResponse({"reason": "client_disconnected"}, status_code=499)
            return await call
        except ServiceError as error:
            headers = {"Retry-After": "1"} if error.status in {429, 503} else None
            return JSONResponse(
                {
                    "request_id": request.state.request_id,
                    "action": "escalate",
                    "reason": error.reason,
                },
                status_code=error.status,
                headers=headers,
            )
        finally:
            disconnected.cancel()
            if not call.done():
                call.cancel()
            await asyncio.gather(call, disconnected, return_exceptions=True)

    return app
