"""Evaluate calibrated selective answering (AUROC, AURC, accuracy@coverage).

    python -m rnsr.eval.selective_eval --run runs/public-dec-v3/financebench-docdb \
        --questions runs/public-arms/questions-financebench.json [--autorater]

Compares legacy hand-coded trust tiers (high/medium/low -> 2/1/0) against:
  1. Mechanical+review selective head (5-fold out-of-fold logistic regression),
  2. 1-shot Sufficient-Context autorater alone (when --autorater is passed),
  3. Combined selective head (mechanical + review + autorater, 5-fold OOF).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from rnsr.harness.selective import (
    FEATURE_NAMES,
    auroc,
    cross_validated_scores,
    extract_features,
    rate_sufficiency,
    risk_coverage_curve,
    vectorize,
)

MECH_FEATURES = tuple(f for f in FEATURE_NAMES if f not in ("sufficiency_score", "autorater_p_correct"))
TIER_SCORE = {"high": 2.0, "medium": 1.0, "low": 0.0}


async def _run_autorater(
    rows: list[dict],
    qmap: dict[str, str],
    cache_path: Path,
    *,
    model_spec: str,
    concurrency: int = 4,
) -> tuple[dict[str, dict], float]:
    cached: dict[str, dict] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    todo = [r for r in rows if r["qid"] not in cached]
    if not todo:
        return cached, 0.0
    from rnsr.eval.rejudge import _make_judge_client

    client, model = _make_judge_client(model_spec)
    sem = asyncio.Semaphore(concurrency)
    spend = 0.0

    async def one(r: dict):
        nonlocal spend
        async with sem:
            res, cost = await rate_sufficiency(client, model, qmap.get(r["qid"], ""), r)
            spend += cost
            return r["qid"], res

    for qid, res in await asyncio.gather(*(one(r) for r in todo)):
        cached[qid] = res
    cache_path.write_text(json.dumps(cached, indent=1), encoding="utf-8")
    return cached, spend


def evaluate_run(
    run_dir: Path,
    questions_path: Path | None = None,
    *,
    rejudged: bool = True,
    autorater_model: str | None = None,
    concurrency: int = 4,
) -> dict:
    src = run_dir / ("results.rejudged.jsonl" if rejudged and (run_dir / "results.rejudged.jsonl").exists() else "results.jsonl")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("status") != "error"]
    qmap: dict[str, str] = {}
    if questions_path and questions_path.exists():
        raw_q = json.loads(questions_path.read_text(encoding="utf-8"))
        qmap = raw_q if isinstance(raw_q, dict) else {q["qid"]: q["question"] for q in raw_q}

    autorater_map: dict[str, dict] = {}
    autorater_spend = 0.0
    if autorater_model:
        cache_file = run_dir / f"sufficiency_{autorater_model.replace(':', '_').replace('/', '_')}.json"
        autorater_map, autorater_spend = asyncio.run(
            _run_autorater(rows, qmap, cache_file, model_spec=autorater_model, concurrency=concurrency)
        )

    y = np.array([1 if r.get("correct") else 0 for r in rows], dtype=np.int64)
    feats = [extract_features(r, autorater=autorater_map.get(r["qid"])) for r in rows]

    tier_scores = np.array([TIER_SCORE.get(str(r.get("tier") or "low"), 0.0) for r in rows], dtype=np.float64)
    X_mech = vectorize(feats, MECH_FEATURES)
    oof_mech = cross_validated_scores(X_mech, y, feature_names=MECH_FEATURES)

    methods: dict[str, dict] = {
        "legacy_tiers": {
            "auroc": auroc(y, tier_scores),
            **risk_coverage_curve(y, tier_scores),
        },
        "mechanical_oof": {
            "auroc": auroc(y, oof_mech),
            **risk_coverage_curve(y, oof_mech),
        },
    }
    if autorater_model:
        raw_p = np.array([f["autorater_p_correct"] for f in feats], dtype=np.float64)
        X_all = vectorize(feats, FEATURE_NAMES)
        oof_all = cross_validated_scores(X_all, y, feature_names=FEATURE_NAMES)
        methods["autorater_alone"] = {
            "auroc": auroc(y, raw_p),
            **risk_coverage_curve(y, raw_p),
        }
        methods["combined_oof"] = {
            "auroc": auroc(y, oof_all),
            **risk_coverage_curve(y, oof_all),
        }

    out = {
        "run_dir": str(run_dir),
        "n": len(rows),
        "base_accuracy": round(float(np.mean(y)), 4) if len(y) else 0.0,
        "autorater_model": autorater_model,
        "autorater_spend_usd": round(autorater_spend, 4),
        "methods": methods,
    }
    (run_dir / "selective_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--questions-json", type=Path, default=None)
    ap.add_argument("--autorater", default=None, help="provider:model for 1-shot sufficiency autorater (e.g. gemini:gemini-3.8-flash)")
    ap.add_argument("-c", "--concurrency", type=int, default=4)
    args = ap.parse_args(argv)
    res = evaluate_run(args.run_dir, args.questions_json, autorater_model=args.autorater, concurrency=args.concurrency)
    print(f"=== Selective answering: {args.run_dir} (n={res['n']}, base_acc={res['base_accuracy']:.1%}, autorater_spend=${res['autorater_spend_usd']:.2f}) ===")
    for name, m in res["methods"].items():
        auc_s = f"{m['auroc']:.3f}" if m["auroc"] is not None else "n/a"
        cov = m["accuracy_at_coverage"]
        print(f"  {name:16s} | AUROC {auc_s} | AURC {m['aurc']:.3f} | Acc@90%={cov.get('90%',0):.1%} @80%={cov.get('80%',0):.1%} @70%={cov.get('70%',0):.1%} @50%={cov.get('50%',0):.1%}")


if __name__ == "__main__":
    main()
