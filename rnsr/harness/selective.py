"""Calibrated selective-answering head (AUROC & risk-coverage curves).

Replaces hand-set trust buckets with a continuous calibrated probability of
correctness learned over structured verification signals (parent certificates,
quote/vision coverage, claim-review outcomes, pushbacks, iteration pressure)
and an optional 1-shot Sufficient-Context autorater (Joren et al., ICLR 2025).

All evaluation metrics (AUROC, AURC, Accuracy@Coverage) are computed strictly
out-of-fold (stratified K-fold CV) or via cross-benchmark transfer so the head
cannot overfit its training benchmark.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rnsr.answer_semantics import is_negative
from rnsr.harness.trajectory import read_trajectory

FEATURE_NAMES: tuple[str, ...] = (
    "has_certificate",
    "quotes_verified_ratio",
    "has_page_vision",
    "zero_quotes",
    "review_supported",
    "review_unverified",
    "contested_reviews",
    "repaired_nudges",
    "negative_audit_flagged",
    "is_absence",
    "table_untrusted_or_unchecked",
    "iters_norm",
    "sufficiency_score",
    "autorater_p_correct",
)

_SUFFICIENCY_SYSTEM = """You are a strict Evidence-Sufficiency Autorater.
Given ONLY a question, a candidate answer, and the cited source evidence, judge:
1. sufficient: Does the cited evidence contain SUFFICIENT, unambiguous information to establish the candidate answer without guessing, extrapolating, or relying on unstated conventions? ("yes" | "ambiguous" | "no")
2. p_correct: Calibrated probability (0.00 to 1.00) that the candidate answer is strictly correct for the exact question asked.
   - Be skeptical of over-claiming boilerplate as an operative legal clause.
   - Be skeptical of metric/formula ambiguity (e.g. unstated ratio definition or unit/rounding mismatch).
   - High confidence (>=0.85) requires direct, unambiguous source alignment.
Return ONLY JSON: {"sufficient":"yes|ambiguous|no","p_correct":0.0,"reason":"one short sentence"}."""


def extract_features(
    row: dict[str, Any],
    *,
    max_iters: int = 24,
    autorater: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract deterministic verification features from a result row + trajectory."""
    traj_path = row.get("trajectory_path")
    recs = read_trajectory(traj_path) if traj_path and Path(traj_path).exists() else []
    end: dict[str, Any] = next((r for r in reversed(recs) if r.get("kind") == "end"), {})
    fin: dict[str, Any] = next((r for r in reversed(recs) if r.get("kind") == "final"), {})
    ev = end.get("evidence") or {}
    ver = fin.get("verification") or {}
    check = ver.get("check") if isinstance(ver, dict) else None

    has_cert = 1.0 if check in ("source_bound_calculation", "source_bound_calculations", "classification_aggregate") else 0.0
    q_tot = int(ev.get("quotes_total") or 0)
    q_ver = int(ev.get("quotes_verified") or 0)
    q_ratio = (q_ver / q_tot) if q_tot > 0 else 0.0
    has_vis = 1.0 if (isinstance(ver, dict) and bool(ver.get("views"))) else 0.0
    zero_q = 1.0 if ev.get("zero_quotes") else 0.0

    cr_status = str(ev.get("claim_review_status") or "unknown")
    rev_sup = 1.0 if cr_status == "supported" else 0.0
    rev_unv = 1.0 if cr_status in ("unverified", "unknown") else 0.0
    contested = min(float(ev.get("contested_reviews") or 0) / 3.0, 1.0)
    nudges = min(float(ev.get("repaired_nudges") or 0) / 3.0, 1.0)
    neg_flag = 1.0 if ev.get("negative_audit") == "flagged" else 0.0
    pred = str(row.get("predicted") or "")
    absence = 1.0 if is_negative(pred) else 0.0
    tbl_statuses = list(ev.get("cited_source_table_statuses") or ev.get("cited_table_statuses") or [])
    tbl_bad = 1.0 if any(s in ("untrusted", "unchecked", "unknown") for s in tbl_statuses) else 0.0
    iters_norm = min(float(row.get("iterations") or 0) / max(1, max_iters), 1.0)

    suf_map = {"yes": 1.0, "ambiguous": 0.5, "no": 0.0}
    suf_score = suf_map.get(str((autorater or {}).get("sufficient") or "").lower(), 0.5)
    p_corr = float((autorater or {}).get("p_correct", 0.5))
    p_corr = max(0.0, min(1.0, p_corr))

    return {
        "has_certificate": has_cert,
        "quotes_verified_ratio": q_ratio,
        "has_page_vision": has_vis,
        "zero_quotes": zero_q,
        "review_supported": rev_sup,
        "review_unverified": rev_unv,
        "contested_reviews": contested,
        "repaired_nudges": nudges,
        "negative_audit_flagged": neg_flag,
        "is_absence": absence,
        "table_untrusted_or_unchecked": tbl_bad,
        "iters_norm": iters_norm,
        "sufficiency_score": suf_score,
        "autorater_p_correct": p_corr,
    }


def _evidence_digest_for_autorater(row: dict[str, Any]) -> str:
    traj_path = row.get("trajectory_path")
    recs = read_trajectory(traj_path) if traj_path and Path(traj_path).exists() else []
    fin: dict[str, Any] = next((r for r in reversed(recs) if r.get("kind") == "final"), {})
    ver = fin.get("verification") or {}
    parts: list[str] = []
    if isinstance(ver, dict):
        for q in (ver.get("quotes") or [])[:4]:
            if isinstance(q, dict):
                ctx = q.get("source_context") or {}
                hdr = ctx.get("table_header") or ""
                txt = str(ctx.get("text") or q.get("quote") or "")[:450]
                parts.append(f"[QUOTE p.{ctx.get('page')} {hdr[:120]}] {txt}")
        for v in (ver.get("views") or [])[:3]:
            if isinstance(v, dict):
                parts.append(f"[PAGE_VISION p.{v.get('page')}] {str(v.get('observation') or '')[:450]}")
        if ver.get("check") in ("source_bound_calculation", "source_bound_calculations"):
            parts.append(f"[CALC_CERTIFICATE] verified_answer={ver.get('answer')}")
    if not parts:
        end: dict[str, Any] = next((r for r in reversed(recs) if r.get("kind") == "end"), {})
        ev = end.get("evidence") or {}
        parts.append(f"[NO_QUOTES negative_audit={ev.get('negative_audit')} claim_review={ev.get('claim_review_status')}]")
    return "\n".join(parts)[:3500]


async def rate_sufficiency(
    client,
    model: str,
    question: str,
    row: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    """1-shot Sufficient-Context + calibrated P(Correct) autorater."""
    prompt = json.dumps({
        "question": question[:1200],
        "candidate_answer": str(row.get("predicted") or "")[:1200],
        "evidence": _evidence_digest_for_autorater(row),
    }, ensure_ascii=False)
    resp = await client.complete(prompt, model=model, system=_SUFFICIENCY_SYSTEM, max_tokens=600)
    text = resp.text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    parsed: dict[str, Any] = {"sufficient": "ambiguous", "p_correct": 0.5, "reason": "parse_failed"}
    if m:
        try:
            raw = json.loads(m.group(0))
            suf = str(raw.get("sufficient") or "ambiguous").strip().lower()
            if suf not in ("yes", "ambiguous", "no"):
                suf = "ambiguous"
            pc = max(0.0, min(1.0, float(raw.get("p_correct", 0.5))))
            parsed = {"sufficient": suf, "p_correct": pc, "reason": str(raw.get("reason") or "")[:200]}
        except Exception:
            pass
    return parsed, float(resp.usage.cost_usd)


@dataclass
class SelectiveHead:
    """L2-regularized logistic regression selective-answering model."""

    feature_names: tuple[str, ...]
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.mean) / self.std
        logits = np.clip(Xn @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "weights": [round(float(w), 6) for w in self.weights],
            "bias": round(float(self.bias), 6),
            "mean": [round(float(m), 6) for m in self.mean],
            "std": [round(float(s), 6) for s in self.std],
        }


def vectorize(feature_dicts: list[dict[str, float]],
              feature_names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    return np.array([[float(d.get(k, 0.0)) for k in feature_names] for d in feature_dicts], dtype=np.float64)


def fit_selective_head(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    l2: float = 1.0,
) -> SelectiveHead:
    """Fit L2-regularized logistic regression via L-BFGS-B (no sklearn needed)."""
    from scipy.optimize import minimize

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xn = (X - mean) / std
    n, d = Xn.shape
    yf = y.astype(np.float64)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = params[:-1], params[-1]
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        nll = -np.mean(yf * np.log(p + eps) + (1.0 - yf) * np.log(1.0 - p + eps))
        reg = 0.5 * (l2 / max(1, n)) * float(np.dot(w, w))
        diff = (p - yf) / max(1, n)
        gw = Xn.T @ diff + (l2 / max(1, n)) * w
        gb = float(np.sum(diff))
        return float(nll + reg), np.append(gw, gb)

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return SelectiveHead(feature_names=feature_names, weights=res.x[:-1], bias=float(res.x[-1]), mean=mean, std=std)


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based AUROC (handles ties via midranks)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def risk_coverage_curve(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Compute AURC and selective accuracy at standard coverage targets."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"n": 0, "base_accuracy": 0.0, "aurc": 0.0, "accuracy_at_coverage": {}}
    order = np.argsort(-s)
    y_sorted = y[order]
    cum_correct = np.cumsum(y_sorted)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = 1.0 - (cum_correct / ks)
    aurc = float(np.mean(risks))
    acc_at: dict[str, float] = {}
    for cov in (0.9, 0.8, 0.7, 0.5):
        k = max(1, int(round(cov * n)))
        acc_at[f"{int(cov * 100)}%"] = round(float(cum_correct[k - 1] / k), 4)
    return {
        "n": n,
        "base_accuracy": round(float(np.mean(y)), 4),
        "aurc": round(aurc, 4),
        "accuracy_at_coverage": acc_at,
    }


def cross_validated_scores(
    X: np.ndarray,
    y: np.ndarray,
    *,
    folds: int = 5,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    l2: float = 2.0,
) -> np.ndarray:
    """Stratified K-fold out-of-fold probability estimates (zero training leakage)."""
    n = len(y)
    oof = np.full(n, float(np.mean(y)) if n else 0.5, dtype=np.float64)
    pos_idx = [i for i in range(n) if y[i] == 1]
    neg_idx = [i for i in range(n) if y[i] == 0]
    k = min(folds, max(2, min(len(pos_idx), len(neg_idx))))
    if not pos_idx or not neg_idx:
        return oof
    fold_ids = np.zeros(n, dtype=np.int64)
    for rank, idx in enumerate(pos_idx):
        fold_ids[idx] = rank % k
    for rank, idx in enumerate(neg_idx):
        fold_ids[idx] = rank % k
    for f in range(k):
        tr = fold_ids != f
        te = fold_ids == f
        if np.sum(y[tr] == 1) == 0 or np.sum(y[tr] == 0) == 0:
            continue
        head = fit_selective_head(X[tr], y[tr], feature_names=feature_names, l2=l2)
        oof[te] = head.predict_proba(X[te])
    return oof
