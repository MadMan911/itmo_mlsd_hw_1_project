import json

import numpy as np
import pytest
from scripts.hw3_common import FEATURES, MODEL, pack_context, predict, supports
from scripts.hw3_data import ROOT, read_jsonl
from scripts.hw3_evaluate import route, token_f1
from scripts.hw3_train import fit
from scripts.hw3_validate import validate_public
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def test_frozen_dataset_has_no_group_or_old_evidence_leakage() -> None:
    validate_public()


def test_portable_model_matches_sklearn_on_unseen_features() -> None:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(80, len(FEATURES)))
    labels = (train[:, 0] + train[:, 1] > 0).astype(int)
    heldout = rng.normal(size=(20, len(FEATURES)))
    portable = fit(train, labels, 0.1)
    scaler = StandardScaler().fit(train)
    estimator = LogisticRegression(C=0.1, max_iter=1000, random_state=42, class_weight="balanced")
    estimator.fit(scaler.transform(train), labels)
    np.testing.assert_allclose(
        predict(portable, heldout),
        estimator.predict_proba(scaler.transform(heldout))[:, 1],
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="Feature contract"):
        predict({**portable, "features": FEATURES[::-1]}, heldout)


def test_context_budget_and_evidence_require_full_span() -> None:
    corpus = [
        {"text": "a " * 500, "url": "s", "start": 0, "end": 1000},
        {"text": "b " * 500, "url": "s", "start": 1000, "end": 2000},
        {"text": "c " * 100, "url": "s", "start": 2000, "end": 2200},
    ]
    assert pack_context([0, 1, 2], corpus, 900) == [0, 2]
    q = {"relevant_url": "s", "evidence_start": 990, "evidence_end": 1010}
    assert not supports(q, corpus[0])
    assert not supports(q, corpus[1])


def test_routing_regression_and_metric_citation_handling() -> None:
    probes = read_jsonl(ROOT / "data/evaluation/hw3_policy.jsonl")
    assert all(route(q["question"]) == q["expected_reason"] for q in probes)
    assert token_f1("60 баллов [1]", "60 баллов") == 1
    assert token_f1("75 баллов [1]", "60 баллов") < 1


def test_artifact_and_calibration_are_bound_to_actual_training() -> None:
    from app.corpus import sha256

    report = json.loads((ROOT / "reports/hw3/training.json").read_text())
    calibration = json.loads((ROOT / "artifacts/hw3/calibration.json").read_text())
    assert sha256(MODEL.read_bytes()) == report["model_sha256"] == calibration["model_sha256"]
    assert report["positive_pairs"] > 0 and report["negative_pairs"] > 0
    assert report["selected_C"] in [r["C"] for r in report["trials"]]
