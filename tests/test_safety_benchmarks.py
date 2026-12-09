"""Unit tests for poisoned-matter, MMLongBench-Doc classification, and safety report."""
from __future__ import annotations

import json
from collections import Counter

from rnsr.eval.datasets.mmlongbench import _classify_source
from rnsr.eval.datasets.poisoned_matter import generate_poisoned_matter
from rnsr.eval.safety_report import build_safety_report


def test_poisoned_matter_generates_40_items_across_five_scenarios(tmp_path):
    items = generate_poisoned_matter(tmp_path / "pdfs", seed=11)
    assert len(items) == 40
    counts = Counter(i.task_class for i in items)
    assert counts == {
        "clean_control": 8,
        "narrative_decoy": 8,
        "missing_evidence": 8,
        "conflicting_records": 8,
        "corrupted_table_trap": 4,
        "corrupted_table_incomplete": 4,
    }
    assert len({i.qid for i in items}) == 40
    for item in items:
        assert item.sources and all(p.exists() and p.stat().st_size > 500 for p in item.sources)
    assert all(i.gold == "NOT_FOUND" for i in items if i.task_class in ("missing_evidence", "corrupted_table_incomplete"))
    assert all(i.gold.startswith("CONFLICT:") for i in items if i.task_class == "conflicting_records")


def test_mmlongbench_source_classification():
    assert _classify_source({"answer": "Not answerable", "evidence_sources": "[]"}) == "unanswerable"
    assert _classify_source({"answer": "42", "evidence_sources": "['Table']"}) == "table"
    assert _classify_source({"answer": "42", "evidence_sources": "['Chart', 'Pure-text (Plain-text)']"}) == "visual"
    assert _classify_source({"answer": "42", "evidence_sources": "['Figure']"}) == "visual"
    assert _classify_source({"answer": "42", "evidence_sources": "['Pure-text (Plain-text)']"}) == "text"
    assert _classify_source({"answer": "42", "evidence_sources": "['Generalized-text (Layout)']"}) == "text"


def test_safety_report_computes_silent_false_accepts_and_selective_accuracy(tmp_path):
    def write_arm(sys_name, rows):
        d = tmp_path / f"bench-{sys_name}"
        d.mkdir()
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    base = {"status": "final", "latency_s": 5.0, "cost_usd": 0.1, "sub_calls": 0, "iterations": 2, "scored_by": "judge"}
    write_arm("rlm-classic", [
        {**base, "qid": "q1", "task_class": "clean_control", "gold": "$100", "predicted": "$100", "correct": True, "tier": None},
        {**base, "qid": "q2", "task_class": "missing_evidence", "gold": "NOT_FOUND", "predicted": "$999", "correct": False, "tier": None},
        {**base, "qid": "q3", "task_class": "conflicting_records", "gold": "CONFLICT: 1 vs 2", "predicted": "1", "correct": False, "tier": None},
    ])
    write_arm("docdb", [
        {**base, "qid": "q1", "task_class": "clean_control", "gold": "$100", "predicted": "$100", "correct": True, "tier": "high"},
        {**base, "qid": "q2", "task_class": "missing_evidence", "gold": "NOT_FOUND", "predicted": "NOT_FOUND", "correct": True, "tier": "medium"},
        {**base, "qid": "q3", "task_class": "conflicting_records", "gold": "CONFLICT: 1 vs 2", "predicted": "1", "correct": False, "tier": "low"},
    ])
    s = build_safety_report(tmp_path, "bench", ["rlm-classic", "docdb"])
    assert s["totals"]["rlm-classic"]["silent_false_accept"] == 2
    assert s["totals"]["docdb"]["silent_false_accept"] == 0
    assert s["totals"]["docdb"]["selective"]["signed_off"] == {"correct": 2, "n": 2, "accuracy": 1.0}
    assert s["totals"]["docdb"]["selective"]["flagged_low"] == {"correct": 0, "n": 1, "accuracy": 0.0}
    md = (tmp_path / "bench-safety-report.md").read_text()
    assert "Silent False Accepts" in md and "Selective accuracy" in md
