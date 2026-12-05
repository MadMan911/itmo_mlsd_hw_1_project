"""Engineering checks use an injected backend, never as ML performance results."""

import asyncio
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.contracts import AskResponse, Control
from app.inference import route
from app.search import Search
from app.service import Service, ServiceError
from app.settings import Settings


class TestBackend:
    __test__ = False
    version = "engineering-test-not-a-model"
    profile = "demo"

    def __init__(self, delay: float = 0.01):
        self.delay = delay
        self.started = threading.Event()
        self.active = self.maximum_active = 0

    def infer(self, question: str, control: Control) -> AskResponse:
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        self.started.set()
        delay = self.delay
        try:
            # Deliberately non-cooperative to test retention after an HTTP timeout.
            time.sleep(delay)
            return AskResponse(
                request_id="",
                action="escalate",
                reason="test_only",
                version=self.version,
                profile=self.profile,
            )
        finally:
            self.active -= 1


async def wait_ready(service: Service) -> None:
    for _ in range(100):
        if service.is_ready():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("Backend did not become ready")


def test_http_new_question_validation_health_and_body_limit() -> None:
    backend = TestBackend()
    app = create_app(Settings(Path(".")), lambda: backend)
    with TestClient(app) as client:
        for _ in range(100):
            if client.get("/health/ready").status_code == 200:
                break
            time.sleep(0.005)
        response = client.post(
            "/v1/ask", json={"question": "Совершенно новый вопрос без ID и разметки"}
        )
        assert response.status_code == 200
        assert response.json()["request_id"] == response.headers["x-request-id"]
        assert response.json()["version"] == backend.version
        assert client.get("/health/live").status_code == 200
        assert client.get("/docs").status_code == 200
        for data in [
            {"question": "  "},
            {"question": "abc", "question_id": "gold"},
            {"question": "x" * 2001},
        ]:
            assert client.post("/v1/ask", json=data).status_code == 422
        assert client.post("/v1/ask", content=b"x" * 17000).status_code == 413
        assert client.get("/metrics").json()["http_counts"]["200"] == 1


def test_failed_startup_stays_live_and_not_ready() -> None:
    def fail() -> TestBackend:
        raise FileNotFoundError("missing-model")

    with TestClient(create_app(Settings(Path(".")), fail)) as client:
        for _ in range(100):
            if client.get("/health/ready").json()["failure"]:
                break
            time.sleep(0.005)
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.post("/v1/ask", json={"question": "Новый вопрос"}).status_code == 503


def test_timeout_retains_slot_until_underlying_work_returns_then_recovers() -> None:
    async def scenario() -> None:
        backend = TestBackend(0.08)
        service = Service(Settings(Path("."), queue_limit=0, deadline_s=0.02), lambda: backend)
        service.start()
        await wait_ready(service)
        try:
            with pytest.raises(ServiceError) as first:
                await service.submit("Новый вопрос", "1", time.monotonic())
            assert first.value.status == 504
            assert service.occupied == 1 and backend.active == 1
            with pytest.raises(ServiceError) as overloaded:
                await service.submit("Другой вопрос", "2", time.monotonic())
            assert overloaded.value.status == 429
            backend.delay = 0
            await asyncio.sleep(0.1)
            assert service.occupied == 0
            assert (await service.submit("После отмены", "3", time.monotonic())).request_id == "3"
            assert backend.maximum_active == 1
        finally:
            await service.close()

    asyncio.run(scenario())


def test_bounded_queue_and_client_cancellation_do_not_launch_parallel_work() -> None:
    async def scenario() -> None:
        backend = TestBackend(0.08)
        service = Service(Settings(Path("."), queue_limit=1, deadline_s=1), lambda: backend)
        service.start()
        await wait_ready(service)
        try:
            first = asyncio.create_task(service.submit("Первый вопрос", "1", time.monotonic()))
            await asyncio.sleep(0.02)
            second = asyncio.create_task(service.submit("Второй вопрос", "2", time.monotonic()))
            await asyncio.sleep(0.01)
            with pytest.raises(ServiceError) as overloaded:
                await service.submit("Третий вопрос", "3", time.monotonic())
            assert overloaded.value.status == 429
            second.cancel()
            await asyncio.gather(second, return_exceptions=True)
            await first
            await asyncio.sleep(0.02)
            assert service.occupied == 0 and backend.maximum_active == 1
            assert service.cancelled == 1
        finally:
            await service.close()

    asyncio.run(scenario())


def test_feature_values_match_frozen_training_implementation_without_qrels() -> None:
    from scripts.hw3_common import FEATURES, Retrieval

    corpus = [
        {"text": "внутренний экзамен русский язык", "title": "Прием", "url": "s"},
        {"text": "документы иностранный перевод", "title": "Документы", "url": "s"},
    ]
    embedding = np.zeros((2, 384))
    embedding[0, 0] = 1
    embedding[1, 1] = 1
    model = {
        "features": FEATURES,
        "coef": [0.1] * 8,
        "mean": [0.0] * 8,
        "scale": [1.0] * 8,
        "intercept": 0,
    }
    search = Search(corpus, embedding, model)
    old = Retrieval.__new__(Retrieval)
    old.corpus = corpus
    old.token_sets = search.word_sets
    old.title_sets = search.title_sets
    bm, dense = np.array([2.0, 1.0]), np.array([0.9, 0.8])
    question = "На каком языке экзамен 2026?"
    np.testing.assert_allclose(
        search.features(question, bm, dense, [0, 1]),
        old.features({"question": question}, bm, dense, [0, 1]),
    )
    # No question ID, label or cached query is present in this inference call.
    assert search.rank(question, embedding[0])[0]
    with pytest.raises(ValueError, match="embedding"):
        search.rank(question, np.array([float("nan")] * 384))


def test_route_regression_and_http_event_loop_remains_responsive() -> None:
    assert route("Как поступить в 2027 году?") == "unsupported_campaign"
    assert route("Позови человека") == "human_or_action_requested"

    async def scenario() -> None:
        app = create_app(Settings(Path(".")), lambda: TestBackend(0.1))
        async with app.router.lifespan_context(app):
            await wait_ready(app.state.service)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                pending = asyncio.create_task(
                    client.post("/v1/ask", json={"question": "Новый вопрос"})
                )
                await asyncio.sleep(0.02)
                assert (await client.get("/health/live")).status_code == 200
                assert not pending.done()
                assert (await pending).status_code == 200

    asyncio.run(scenario())


def test_worker_exception_fails_closed_instead_of_hanging_next_request() -> None:
    class BrokenBackend(TestBackend):
        def infer(self, question: str, control: Control) -> AskResponse:
            raise RuntimeError("injected worker failure")

    async def scenario() -> None:
        service = Service(Settings(Path(".")), BrokenBackend)
        service.start()
        await wait_ready(service)
        try:
            with pytest.raises(ServiceError) as first:
                await service.submit("Новый вопрос", "1", time.monotonic())
            assert first.value.status == 503
            assert not service.is_ready() and service.occupied == 0
            with pytest.raises(ServiceError) as second:
                await service.submit("Следующий вопрос", "2", time.monotonic())
            assert second.value.status == 503
        finally:
            await service.close()

    asyncio.run(scenario())


def test_unicode_token_budget_is_rejected_before_encoder_or_mlx_imports() -> None:
    from app.inference import NeuralBackend

    class HugeTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "oversized-token-prompt"

        def encode(self, text):
            return [1] * 3073

    backend = NeuralBackend.__new__(NeuralBackend)
    backend.version = "bounds-test"
    backend.profile = "full"
    backend.tokenizer = HugeTokenizer()
    result = backend.infer("Редкие символы", Control(time.monotonic() + 1))
    assert result.action == "escalate" and result.reason == "input_token_budget_exceeded"
    assert result.generated_tokens == 0 and result.draft_answer is None
