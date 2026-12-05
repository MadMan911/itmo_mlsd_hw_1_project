"""Shared retrieval, source evaluation and portable learned scoring for HW3."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from scripts.hw3_data import CORPUS, QUESTIONS, ROOT, read_jsonl

from app.corpus import sha256, tokens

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
CACHE = ROOT / "models/hw3_embeddings.npz"
MODEL = ROOT / "artifacts/hw3/reranker.json"


def stable_rank(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def supports(q: dict, c: dict) -> bool:
    return (
        q["relevant_url"] == c["url"]
        and c["start"] <= q["evidence_start"]
        and c["end"] >= q["evidence_end"]
    )


def pack_context(indices: list[int], corpus: list[dict], budget: int = 900) -> list[int]:
    selected, used, seen = [], 0, set()
    for i in indices[:10]:
        c = corpus[i]
        # Identical snippets contribute no new evidence.
        key = sha256(c["text"].encode())
        count = len(c["text"].split())
        if key in seen or used + count > budget:
            continue
        selected.append(i)
        used += count
        seen.add(key)
    return selected


class Retrieval:
    def __init__(self) -> None:
        self.corpus = read_jsonl(CORPUS)
        self.questions = read_jsonl(QUESTIONS)
        cache = np.load(CACHE, allow_pickle=False)
        if str(cache["corpus_sha256"]) != sha256(CORPUS.read_bytes()):
            raise ValueError("Embedding corpus mismatch")
        if str(cache["questions_sha256"]) != sha256(QUESTIONS.read_bytes()):
            raise ValueError("Embedding questions mismatch")
        self.embeddings = cache["passages"]
        self.query_embeddings = dict(
            zip(cache["question_ids"].tolist(), cache["queries"], strict=True)
        )
        self.token_sets = [set(tokens(c["text"])) for c in self.corpus]
        self.title_sets = [set(tokens(c["title"])) for c in self.corpus]
        self.bm25 = BM25Okapi([tokens(c["text"]) for c in self.corpus], k1=1.5, b=0.75)

    def candidates(self, q: dict) -> tuple[np.ndarray, np.ndarray, list[int]]:
        bm = self.bm25.get_scores(tokens(q["question"]))
        dense = self.embeddings @ self.query_embeddings[q["question_id"]]
        candidates = sorted(set(stable_rank(bm)[:30].tolist() + stable_rank(dense)[:30].tolist()))
        return bm, dense, candidates

    def features(self, q: dict, bm: np.ndarray, dense: np.ndarray, ids: list[int]) -> np.ndarray:
        query = set(tokens(q["question"]))
        numeric = set(re.findall(r"\d+", q["question"]))
        br, dr = np.empty(len(bm), int), np.empty(len(dense), int)
        br[stable_rank(bm)] = np.arange(len(bm)) + 1
        dr[stable_rank(dense)] = np.arange(len(dense)) + 1
        rows = []
        for i in ids:
            words = self.token_sets[i]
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
        return np.asarray(rows)

    def rank(self, q: dict, model: dict | None = None) -> tuple[list[int], float, int]:
        bm, dense, ids = self.candidates(q)
        if model is None:
            order = stable_rank(bm).tolist()
            top = max(float(bm[order[0]]), 0)
            confidence = top / (top + 10)
        else:
            scores = predict(model, self.features(q, bm, dense, ids))
            order = [ids[i] for i in stable_rank(scores)]
            confidence = float(scores.max())
        return order, confidence, sum(supports(q, self.corpus[i]) for i in ids)


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    if model["features"] != FEATURES:
        raise ValueError("Feature contract mismatch")
    z = ((x - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"])
    z += model["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def metrics(q: dict, order: list[int], corpus: list[dict]) -> dict:
    ranks = [r for r, i in enumerate(order[:10], 1) if supports(q, corpus[i])]
    context = pack_context(order, corpus)
    return {
        "hit_at_5": int(any(r <= 5 for r in ranks)),
        "mrr_at_10": 1 / ranks[0] if ranks else 0,
        "context_evidence": int(any(supports(q, corpus[i]) for i in context)),
        "source_hit_at_5": int(any(corpus[i]["url"] == q["relevant_url"] for i in order[:5])),
    }


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
