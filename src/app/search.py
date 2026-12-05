"""Label-free M1 scoring; feature order is the frozen HW3 training contract."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from app.corpus import sha256, tokens

Array = NDArray[np.float64]
FEATURES = [
    "bm25_relative",
    "cosine",
    "query_overlap",
    "jaccard",
    "title_overlap",
    "log_words",
    "rrf",
    "numeric_overlap",
]


class Search:
    def __init__(self, corpus: list[dict[str, Any]], embeddings: Array, model: dict[str, Any]):
        if not corpus or embeddings.shape != (len(corpus), 384):
            raise ValueError("Invalid corpus/embedding dimensions")
        if not np.isfinite(embeddings).all():
            raise ValueError("Non-finite passage embeddings")
        if model["features"] != FEATURES or len(model["coef"]) != len(FEATURES):
            raise ValueError("Frozen feature contract mismatch")
        if np.any(np.asarray(model["scale"]) <= 0):
            raise ValueError("Invalid feature scales")
        self.corpus, self.embeddings, self.model = corpus, embeddings, model
        self.word_sets = [set(tokens(c["text"])) for c in corpus]
        self.title_sets = [set(tokens(c["title"])) for c in corpus]
        self.bm25 = BM25Okapi([tokens(c["text"]) for c in corpus], k1=1.5, b=0.75)

    def features(self, question: str, bm: Array, dense: Array, ids: list[int]) -> Array:
        query = set(tokens(question))
        numeric = set(re.findall(r"\d+", question))
        br, dr = np.empty(len(bm), int), np.empty(len(dense), int)
        br[np.argsort(-bm, kind="stable")] = np.arange(len(bm)) + 1
        dr[np.argsort(-dense, kind="stable")] = np.arange(len(dense)) + 1
        rows = []
        for i in ids:
            words = self.word_sets[i]
            rows.append(
                [
                    bm[i] / max(float(bm.max()), 1e-8),
                    dense[i],
                    len(query & words) / max(len(query), 1),
                    len(query & words) / max(len(query | words), 1),
                    len(query & self.title_sets[i]) / max(len(query), 1),
                    np.log1p(len(words)) / 6,
                    60 * (1 / (60 + br[i]) + 1 / (60 + dr[i])),
                    len(numeric & words) / max(len(numeric), 1),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def rank(self, question: str, embedding: Array) -> tuple[list[int], float]:
        if embedding.shape != (384,) or not np.isfinite(embedding).all():
            raise ValueError("Invalid query embedding")
        bm = np.asarray(self.bm25.get_scores(tokens(question)), dtype=np.float64)
        dense = self.embeddings @ embedding
        ids = sorted(
            set(
                np.argsort(-bm, kind="stable")[:30].tolist()
                + np.argsort(-dense, kind="stable")[:30].tolist()
            )
        )
        x = self.features(question, bm, dense, ids)
        z = (x - np.asarray(self.model["mean"])) / np.asarray(self.model["scale"])
        z = z @ np.asarray(self.model["coef"]) + self.model["intercept"]
        scores = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
        return [ids[i] for i in np.argsort(-scores, kind="stable")], float(scores.max())

    def pack(self, order: list[int]) -> list[int]:
        selected, seen, used = [], set(), 0
        for i in order[:10]:
            text = self.corpus[i]["text"]
            key, words = sha256(text.encode()), len(text.split())
            if key not in seen and used + words <= 900:
                selected.append(i)
                seen.add(key)
                used += words
        return selected


def load_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def load_corpus(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
