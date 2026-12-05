"""Fit a logistic reranker; choose C on validation before opening held-out labels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scripts.hw3_common import (
    FEATURES,
    MODEL,
    QUESTIONS,
    ROOT,
    Retrieval,
    metrics,
    supports,
    write_json,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from app.corpus import sha256


def pairs(retrieval: Retrieval, split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, groups = [], [], []
    for q in retrieval.questions:
        if q["split"] != split:
            continue
        bm, dense, ids = retrieval.candidates(q)
        # Do not inject a positive in validation or silently assume all queries are retrievable.
        xs.extend(retrieval.features(q, bm, dense, ids))
        ys.extend(int(supports(q, retrieval.corpus[i])) for i in ids)
        groups.extend([q["group_id"]] * len(ids))
    return np.asarray(xs), np.asarray(ys), groups


def fit(x: np.ndarray, y: np.ndarray, c: float) -> dict:
    scaler = StandardScaler().fit(x)
    estimator = LogisticRegression(C=c, max_iter=1000, random_state=42, class_weight="balanced")
    estimator.fit(scaler.transform(x), y)
    return {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": estimator.coef_[0].tolist(),
        "intercept": float(estimator.intercept_[0]),
        "C": c,
        "class_weight": "balanced",
        "random_state": 42,
    }


def evaluate(retrieval: Retrieval, split: str, model: dict | None) -> dict:
    rows = [
        metrics(q, retrieval.rank(q, model)[0], retrieval.corpus)
        for q in retrieval.questions
        if q["split"] == split
    ]
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def main() -> None:
    from scripts.hw3_common import predict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model_path = args.output_dir / "reranker.json" if args.output_dir else MODEL
    report_path = (
        args.output_dir / "training.json" if args.output_dir else ROOT / "reports/hw3/training.json"
    )
    if model_path.exists() or report_path.exists():
        raise FileExistsError("A model already exists; preserve the first evaluation contract")
    retrieval = Retrieval()
    x, y, groups = pairs(retrieval, "train")
    xv, yv, _ = pairs(retrieval, "validation")
    trials = []
    models = []
    for c in [0.01, 0.1, 1.0, 10.0]:
        model = fit(x, y, c)
        models.append(model)
        trials.append(
            {
                "C": c,
                "validation": evaluate(retrieval, "validation", model),
                "train_log_loss": float(log_loss(y, predict(model, x))),
                "validation_log_loss": float(log_loss(yv, predict(model, xv))),
            }
        )
    best = max(range(len(trials)), key=lambda i: (trials[i]["validation"]["mrr_at_10"], -i))
    model = models[best]
    model["questions_sha256"] = sha256(QUESTIONS.read_bytes())
    model["selection"] = "maximum validation evidence MRR@10, ties smaller C; no test selection"
    write_json(model_path, model)
    learning = []
    family_ids = sorted(set(groups))
    for fraction in [0.25, 0.5, 0.75, 1.0]:
        chosen = set(family_ids[: max(1, int(len(family_ids) * fraction))])
        mask = np.array([g in chosen for g in groups])
        partial = fit(x[mask], y[mask], model["C"])
        learning.append(
            {
                "train_groups": len(chosen),
                "train_pairs": int(mask.sum()),
                "train_log_loss": float(log_loss(y[mask], predict(partial, x[mask]))),
                "validation_log_loss": float(log_loss(yv, predict(partial, xv))),
            }
        )
    report = {
        "training_pairs": len(y),
        "positive_pairs": int(y.sum()),
        "negative_pairs": int((y == 0).sum()),
        "training_groups": len(Counter(groups)),
        "trials": trials,
        "selected_C": model["C"],
        "learning_curve": learning,
        "train": evaluate(retrieval, "train", model),
        "validation_B0": evaluate(retrieval, "validation", None),
        "validation_M1": evaluate(retrieval, "validation", model),
        "model_sha256": sha256(model_path.read_bytes()),
        "label_limitation": "unjudged candidates treated as negatives; qrels incomplete",
        "training_boundary": "only train fits scaler/weights; validation selects C; test unused",
    }
    write_json(report_path, report)
    print(report)


if __name__ == "__main__":
    main()
