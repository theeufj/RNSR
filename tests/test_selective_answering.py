"""Unit tests for calibrated selective answering (AUROC, AURC, OOF CV, autorater)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rnsr.harness.selective import (
    FEATURE_NAMES,
    auroc,
    cross_validated_scores,
    fit_selective_head,
    rate_sufficiency,
    risk_coverage_curve,
    vectorize,
)
from rnsr.llm.mock import MockLLM


def test_auroc_and_risk_coverage_math():
    y = np.array([1, 1, 1, 0, 0, 0])
    perfect = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    assert auroc(y, perfect) == pytest.approx(1.0)
    rc = risk_coverage_curve(y, perfect)
    assert rc["base_accuracy"] == pytest.approx(0.5)
    assert rc["accuracy_at_coverage"]["50%"] == pytest.approx(1.0)
    assert rc["aurc"] < 0.25

    inverted = 1.0 - perfect
    assert auroc(y, inverted) == pytest.approx(0.0)
    ties = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert auroc(y, ties) == pytest.approx(0.5)


def test_selective_head_and_oof_cv_separate_signal():
    rng = np.random.default_rng(7)
    n = 60
    y = np.array([1] * 30 + [0] * 30)
    feats = []
    for label in y:
        feats.append({
            "has_certificate": float(label if rng.random() < 0.8 else 1 - label),
            "review_supported": float(label if rng.random() < 0.85 else 1 - label),
            "contested_reviews": float(0.0 if label else 0.7),
            "autorater_p_correct": float(0.85 if label else 0.25) + float(rng.normal(0, 0.1)),
        })
    X = vectorize(feats, FEATURE_NAMES)
    head = fit_selective_head(X, y)
    assert head.predict_proba(X).shape == (n,)
    oof = cross_validated_scores(X, y, folds=5)
    auc = auroc(y, oof)
    assert auc is not None and auc > 0.85
    rc = risk_coverage_curve(y, oof)
    assert rc["accuracy_at_coverage"]["50%"] > rc["base_accuracy"] + 0.25


async def test_rate_sufficiency_parses_json_and_clamps():
    mock = MockLLM(default=json.dumps({
        "sufficient": "yes", "p_correct": 0.92, "reason": "Direct balance-sheet line item."
    }))
    row = {"qid": "q1", "predicted": "$5466.3 million", "trajectory_path": ""}
    res, cost = await rate_sufficiency(mock, "mock-model", "What are liabilities?", row)
    assert res["sufficient"] == "yes" and res["p_correct"] == pytest.approx(0.92)
    assert cost >= 0.0
