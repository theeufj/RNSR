"""Offline empirical audit of trust-tier signals over recorded benchmark runs.

Reads existing labelled outcomes and trajectories under ``runs/`` without
making any LLM calls, measuring how strongly each mechanical signal in
``AnswerEvidence`` predicts an actual miss and simulating alternative
``assign_tier()`` rules before changing code.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rnsr.harness.evidence import AnswerEvidence, assign_tier, from_records
from rnsr.harness.trajectory import read_trajectory

_CERT_CHECKS = {"source_bound_calculation", "source_bound_calculations", "classification_aggregate"}


@dataclass
class LabelledRecord:
    dataset: str
    qid: str
    correct: bool
    tier: str
    status: str
    evidence: dict
    has_certificate: bool = False
    parent_executed_certificate: bool = False
    source_table_unchecked: bool = False
    page_candidate_table_unchecked: bool = False
    repaired_nudge_count: int = 0
    contested_review_count: int = 0
    review_halted: bool = False
    claim_review_status: str = "unknown"
    zero_quotes: bool = False
    negative_audit: str = "none"
    budget_warned: bool = False


def _inspect_trajectory(path: Path, qid: str | None = None) -> dict:
    """Extract granular evidence signals from one JSONL trajectory."""
    records = read_trajectory(path)
    end = next((r for r in reversed(records) if r.get("kind") == "end"), {})
    final = next((r for r in reversed(records) if r.get("kind") == "final"), {})
    ver = final.get("verification") or {}
    if qid is not None and isinstance(ver, dict) and qid in ver and isinstance(ver[qid], dict):
        field_ver = ver[qid]
    elif isinstance(ver, dict):
        field_ver = ver
    else:
        field_ver = {}

    check = field_ver.get("check")
    has_cert = check in _CERT_CHECKS
    parent_exec = False
    if has_cert:
        for rec in field_ver.get("records") or []:
            if (isinstance(rec, dict) and rec.get("kind") == "aggregate"
                    and rec.get("selection_executed_by") == "parent"):
                parent_exec = True
        if check == "classification_aggregate" and (field_ver.get("classification") or {}).get("certified"):
            parent_exec = True

    src_tables = field_ver.get("source_tables") or []
    source_unchecked = any(
        isinstance(t, dict) and t.get("binding") == "source"
        and t.get("status") in ("unchecked", "untrusted", "unknown")
        for t in src_tables
    )
    page_unchecked = any(
        isinstance(t, dict) and t.get("binding") == "quoted_page_candidate"
        and t.get("status") in ("unchecked", "untrusted", "unknown")
        for t in src_tables
    )

    repaired_nudges = sum(
        1 for r in records if r.get("kind") in ("completeness_pushback", "certificate_nudge")
    )
    contested_reviews = sum(
        1 for r in records
        if r.get("kind") == "claim_review_decision" and r.get("supported") is False
    )
    review_halted = any(r.get("kind") == "claim_review_halted" for r in records)

    ev = end.get("evidence")
    if not isinstance(ev, dict):
        ev = from_records(records, qid=qid).to_dict()
    return {
        "evidence": ev,
        "has_certificate": has_cert,
        "parent_executed_certificate": parent_exec,
        "source_table_unchecked": source_unchecked,
        "page_candidate_table_unchecked": page_unchecked,
        "repaired_nudge_count": repaired_nudges,
        "contested_review_count": contested_reviews,
        "review_halted": review_halted,
    }


def load_eval_run(run_dir: str | Path, *, label: str | None = None) -> list[LabelledRecord]:
    """Load labelled items from an ``rnsr eval`` output directory."""
    root = Path(run_dir)
    dataset = label or root.name
    src = root / "results.rejudged.jsonl"
    if not src.exists():
        src = root / "results.jsonl"
    if not src.exists():
        return []
    out: list[LabelledRecord] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "error" or row.get("correct") is None:
            continue
        tpath = Path(row["trajectory_path"]) if row.get("trajectory_path") else None
        if tpath and not tpath.exists():
            alt = root / "trajectories" / tpath.name
            tpath = alt if alt.exists() else None
        info = _inspect_trajectory(tpath) if tpath else {"evidence": {}}
        ev = info["evidence"]
        out.append(LabelledRecord(
            dataset=dataset,
            qid=str(row.get("qid", "")),
            correct=bool(row["correct"]),
            tier=str(ev.get("tier") or "unknown"),
            status=str(row.get("status") or ev.get("status") or "unknown"),
            evidence=ev,
            has_certificate=info.get("has_certificate", False),
            parent_executed_certificate=info.get("parent_executed_certificate", False),
            source_table_unchecked=info.get("source_table_unchecked", False),
            page_candidate_table_unchecked=info.get("page_candidate_table_unchecked", False),
            repaired_nudge_count=info.get("repaired_nudge_count", 0),
            contested_review_count=info.get("contested_review_count", 0),
            review_halted=info.get("review_halted", False),
            claim_review_status=str(ev.get("claim_review_status") or "unknown"),
            zero_quotes=bool(ev.get("zero_quotes")),
            negative_audit=str(ev.get("negative_audit") or "none"),
            budget_warned=bool(ev.get("budget_warned")),
        ))
    return out


def load_matter_run(score_dir: str | Path, *, work_dir: str | Path | None = None,
                    label: str | None = None) -> list[LabelledRecord]:
    """Load labelled items from an ``rnsr regress`` score directory."""
    sdir = Path(score_dir)
    comp = sdir / "comparison.csv"
    if not comp.exists():
        return []
    dataset = label or sdir.parent.name
    by_question: dict[str, dict] = {}
    if work_dir is not None:
        partial = Path(work_dir) / "answers_partial.jsonl"
        if partial.exists():
            for line in partial.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = str(rec.get("q") or "").strip()
                if q:
                    by_question[q] = rec.get("result") or {}
    out: list[LabelledRecord] = []
    traj_cache: dict[tuple[str, str | None], dict] = {}
    with comp.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            verdict = (row.get("verdict") or "").strip().upper()
            if not verdict or verdict == "SKIP":
                continue
            correct = verdict == "OK"
            qtext = (row.get("question") or "").strip()
            batch_res = by_question.get(qtext) or {}
            ev = batch_res.get("evidence") or {}
            tpaths = batch_res.get("trajectory_paths") or []
            tinfo: dict = {}
            for raw_tp in tpaths:
                tp = Path(raw_tp)
                if not tp.exists() and work_dir is not None:
                    alt = Path(work_dir) / "trajectories" / tp.name
                    tp = alt if alt.exists() else tp
                if tp.exists():
                    key = (str(tp), None)
                    if key not in traj_cache:
                        traj_cache[key] = _inspect_trajectory(tp)
                    tinfo = traj_cache[key]
                    break
            ev = ev or tinfo.get("evidence") or {}
            cited_statuses = ev.get("cited_table_statuses") or []
            has_unchecked = any(s in ("unchecked", "untrusted", "unknown") for s in cited_statuses)
            out.append(LabelledRecord(
                dataset=dataset,
                qid=str(row.get("field_id") or ""),
                correct=correct,
                tier=str(row.get("tier") or ev.get("tier") or "unknown"),
                status=str(batch_res.get("status") or ev.get("status") or "final"),
                evidence=ev,
                has_certificate=tinfo.get("has_certificate", False),
                parent_executed_certificate=tinfo.get("parent_executed_certificate", False),
                source_table_unchecked=tinfo.get("source_table_unchecked", False),
                page_candidate_table_unchecked=tinfo.get("page_candidate_table_unchecked", has_unchecked),
                repaired_nudge_count=tinfo.get("repaired_nudge_count", 0),
                contested_review_count=tinfo.get("contested_review_count", int(ev.get("pushbacks") or 0)),
                review_halted=tinfo.get("review_halted", False),
                claim_review_status=str(ev.get("claim_review_status") or "unknown"),
                zero_quotes=bool(ev.get("zero_quotes")),
                negative_audit=str(ev.get("negative_audit") or "none"),
                budget_warned=bool(ev.get("budget_warned")),
            ))
    return out


SIGNAL_EXTRACTORS: dict[str, Callable[[LabelledRecord], bool]] = {
    "status_not_final": lambda r: r.status != "final",
    "claim_review_unverified": lambda r: r.claim_review_status == "unverified",
    "review_halted": lambda r: r.review_halted,
    "any_pushback": lambda r: (r.repaired_nudge_count + r.contested_review_count) > 0
    or bool(r.evidence.get("pushbacks")),
    "repaired_nudge_only": lambda r: r.repaired_nudge_count > 0 and r.contested_review_count == 0,
    "contested_review": lambda r: r.contested_review_count > 0,
    "source_table_unchecked": lambda r: r.source_table_unchecked,
    "page_candidate_table_unchecked": lambda r: r.page_candidate_table_unchecked,
    "zero_quotes": lambda r: r.zero_quotes,
    "negative_audit_survived": lambda r: r.negative_audit == "survived",
    "budget_warned": lambda r: r.budget_warned,
    "has_certificate": lambda r: r.has_certificate,
}


def signal_lift(records: list[LabelledRecord]) -> list[dict]:
    """Compute miss-prediction lift for every tracked mechanical signal."""
    total_misses = sum(1 for r in records if not r.correct)
    rows: list[dict] = []
    for name, fn in SIGNAL_EXTRACTORS.items():
        flagged = [r for r in records if fn(r)]
        clear = [r for r in records if not fn(r)]
        f_miss = sum(1 for r in flagged if not r.correct)
        c_miss = sum(1 for r in clear if not r.correct)
        f_rate = f_miss / len(flagged) if flagged else 0.0
        c_rate = c_miss / len(clear) if clear else 0.0
        rows.append({
            "signal": name,
            "n_flagged": len(flagged),
            "n_total": len(records),
            "flag_rate": round(len(flagged) / len(records), 4) if records else 0.0,
            "miss_rate_flagged": round(f_rate, 4),
            "miss_rate_clear": round(c_rate, 4),
            "lift": round(f_rate / c_rate, 3) if c_rate > 0 else (float("inf") if f_rate > 0 else 1.0),
            "miss_recall": round(f_miss / total_misses, 4) if total_misses else 0.0,
        })
    return rows


def evaluate_policy(records: list[LabelledRecord],
                    tier_fn: Callable[[LabelledRecord], str]) -> dict:
    """Summarize accuracy, auto-accept rate, and review recall for a tier rule."""
    buckets: dict[str, list[LabelledRecord]] = {"high": [], "medium": [], "low": []}
    for r in records:
        t = tier_fn(r)
        buckets.setdefault(t, []).append(r)
    total = len(records)
    total_misses = sum(1 for r in records if not r.correct)
    non_high_misses = sum(1 for r in buckets["medium"] + buckets["low"] if not r.correct)

    def _acc(items: list[LabelledRecord]) -> float | None:
        return round(sum(1 for x in items if x.correct) / len(items), 4) if items else None

    return {
        "n": total,
        "accuracy": _acc(records),
        "high_n": len(buckets["high"]),
        "high_acc": _acc(buckets["high"]),
        "medium_n": len(buckets["medium"]),
        "medium_acc": _acc(buckets["medium"]),
        "low_n": len(buckets["low"]),
        "low_acc": _acc(buckets["low"]),
        "auto_accept_rate": round(len(buckets["high"]) / total, 4) if total else 0.0,
        "review_recall": round(non_high_misses / total_misses, 4) if total_misses else 1.0,
    }


def discover_runs(runs_root: str | Path) -> list[LabelledRecord]:
    """Load the standard October/current DocDB run directories under ``runs_root``."""
    root = Path(runs_root)
    records: list[LabelledRecord] = []
    # Small synthetic matters
    matters_dir = root / "matters-bench"
    if matters_dir.is_dir():
        for matter in sorted(matters_dir.iterdir()):
            if (matter / "score" / "comparison.csv").exists():
                records.extend(load_matter_run(
                    matter / "score", work_dir=matter / "work",
                    label=f"matters/{matter.name}",
                ))
    # Dense hetero matter and TS6
    for name in ("dense-hetero-arms", "ts6-arms"):
        score_dir = root / name / "docdb" / "score"
        work_dir = root / name / "work"
        if not work_dir.exists():
            work_dir = root / name / "docdb" / "work"
        if (score_dir / "comparison.csv").exists():
            records.extend(load_matter_run(score_dir, work_dir=work_dir, label=name))
    # Public eval DocDB runs
    for rel in (
        "public-full/financebench-docdb",
        "public-arms/oolong-docdb",
        "public-arms/cuad-long-docdb",
    ):
        d = root / rel
        if d.is_dir():
            records.extend(load_eval_run(d, label=rel))
    return records


def _evidence_from_record(rec: LabelledRecord) -> AnswerEvidence:
    ev = rec.evidence or {}
    source_statuses = ["unchecked"] if rec.source_table_unchecked else []
    page_statuses = ["unchecked"] if rec.page_candidate_table_unchecked else []
    for s in ev.get("cited_table_statuses") or []:
        if s in ("untrusted", "unknown") or (s in ("trusted", "reextracted") and not source_statuses):
            source_statuses.append(s)
    return AnswerEvidence(
        quotes_total=int(ev.get("quotes_total") or 0),
        quotes_verified=int(ev.get("quotes_verified") or 0),
        third_strike=bool(ev.get("third_strike")),
        zero_quotes=rec.zero_quotes,
        negative_audit=rec.negative_audit if rec.negative_audit in ("none", "probed", "flagged", "survived") else "none",
        pushbacks=rec.repaired_nudge_count + rec.contested_review_count,
        repaired_nudges=rec.repaired_nudge_count,
        contested_reviews=rec.contested_review_count,
        source=ev.get("source") if ev.get("source") in ("final", "final_var", "recovered") else "final",
        rungs_used=list(ev.get("rungs_used") or []),
        docs_cited=list(ev.get("docs_cited") or []),
        cited_table_statuses=list(ev.get("cited_table_statuses") or []),
        cited_source_table_statuses=list(dict.fromkeys(source_statuses)),
        cited_page_table_statuses=list(dict.fromkeys(page_statuses)),
        cited_tables=list(ev.get("cited_tables") or []),
        claim_review_status=rec.claim_review_status if rec.claim_review_status in (
            "supported", "disabled", "not_applicable", "unverified", "unknown") else "unknown",
        claim_review_required=bool(ev.get("claim_review_required", True)),
        agreement=ev.get("agreement"),
        resolved_by=ev.get("resolved_by"),
        votes=list(ev.get("votes") or []),
        health_grade=ev.get("health_grade"),
        health_degraded_global=False if ev.get("health_grade") == "degraded" else None,
        budget_warned=rec.budget_warned,
        status=rec.status if rec.status in ("final", "recovered", "budget_exhausted", "error", "unanswered") else "final",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline trust-tier signal audit over runs/")
    parser.add_argument("--runs-root", default="runs", help="Root runs directory")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    records = discover_runs(args.runs_root)
    by_dataset: dict[str, list[LabelledRecord]] = {}
    for r in records:
        by_dataset.setdefault(r.dataset, []).append(r)

    report = {
        "total_records": len(records),
        "datasets": {
            name: evaluate_policy(items, lambda r: assign_tier(_evidence_from_record(r)))
            for name, items in sorted(by_dataset.items())
        },
        "overall_recorded_tier": evaluate_policy(records, lambda r: r.tier),
        "overall_current_rule": evaluate_policy(records, lambda r: assign_tier(_evidence_from_record(r))),
        "signal_lift": signal_lift(records),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
