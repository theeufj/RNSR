"""Offline trust-tier signal calibration analyzer."""

from __future__ import annotations

import json

from rnsr.eval.tier_calibration import (
    LabelledRecord,
    evaluate_policy,
    load_eval_run,
    load_matter_run,
    signal_lift,
)


def test_signal_lift_and_policy_summary():
    records = [
        LabelledRecord("d", "q1", True, "high", "final", {}, contested_review_count=0),
        LabelledRecord("d", "q2", True, "high", "final", {}, contested_review_count=0),
        LabelledRecord("d", "q3", False, "medium", "final", {}, contested_review_count=1, budget_warned=True),
        LabelledRecord("d", "q4", False, "low", "final", {}, claim_review_status="unverified", review_halted=True),
    ]
    lifts = {row["signal"]: row for row in signal_lift(records)}
    assert lifts["contested_review"]["n_flagged"] == 1
    assert lifts["contested_review"]["miss_rate_flagged"] == 1.0
    assert lifts["review_halted"]["miss_recall"] == 0.5
    summary = evaluate_policy(records, lambda r: r.tier)
    assert summary["high_acc"] == 1.0
    assert summary["auto_accept_rate"] == 0.5
    assert summary["review_recall"] == 1.0


def test_loaders_parse_eval_and_matter_layouts(tmp_path):
    eval_dir = tmp_path / "eval_run"
    traj_dir = eval_dir / "trajectories"
    traj_dir.mkdir(parents=True)
    tpath = traj_dir / "q1.jsonl"
    tpath.write_text("\n".join([
        json.dumps({"kind": "start", "mode": "docdb", "claim_review_enabled": True}),
        json.dumps({"kind": "certificate_nudge", "fields": ["answer"]}),
        json.dumps({"kind": "final", "value": "42", "verification": {
            "passed": True, "quotes": [{"matched": True}],
            "source_tables": [{"table": "t_a_001", "status": "unchecked", "binding": "quoted_page_candidate"}],
        }}),
        json.dumps({"kind": "end", "status": "final", "evidence": {
            "tier": "medium", "claim_review_status": "supported", "claim_review_required": True,
        }}),
    ]) + "\n", encoding="utf-8")
    (eval_dir / "results.rejudged.jsonl").write_text(json.dumps({
        "qid": "q1", "correct": True, "status": "final", "trajectory_path": str(tpath),
    }) + "\n", encoding="utf-8")

    eval_recs = load_eval_run(eval_dir)
    assert len(eval_recs) == 1
    assert eval_recs[0].repaired_nudge_count == 1
    assert eval_recs[0].contested_review_count == 0
    assert eval_recs[0].page_candidate_table_unchecked is True

    score_dir = tmp_path / "score"
    score_dir.mkdir()
    (score_dir / "comparison.csv").write_text(
        "field_id,verdict,scored_by,tier,golden,answer,question\n"
        "f1,OK,string,high,Yes,Yes,Is it signed?\n"
        "f2,DIFF,judge,medium,No,Yes,Was notice given?\n",
        encoding="utf-8",
    )
    matter_recs = load_matter_run(score_dir)
    assert [(r.qid, r.correct) for r in matter_recs] == [("f1", True), ("f2", False)]
