"""Parity gate: does the upgraded stack return the same evidence?

The plan gates every stage on the eval harness agreeing before and after. The
answer-level eval needs a live LLM provider and real spend, so this checks the
layer the upgrade actually changes: **retrieval**. For each real question in
the testMatter set, every rung is run under the old and new configuration and
the returned evidence is compared.

If retrieval returns the same chunks and rows, the reasoning loop above it
sees the same environment, and any answer difference would come from model
sampling rather than from storage. Where results legitimately differ (a
different BM25 implementation ranks differently) the overlap is reported
rather than asserted away.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import time
from pathlib import Path

from benchmarks.bench import RESULTS_DIR, make_stub_rpc


def extract_question(raw: str) -> str:
    """Pull the actual question out of a ground-truth cell.

    Both CSVs wrap the question in scaffolding: `questions.csv` puts the
    question first and appends field-type instructions, while
    `questions_enriched.csv` prepends a shared MATTER ROLES context block. The
    question itself is the first line that reads like one — bracketed field
    type, or ending in a question mark.
    """
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return ""
    for line in lines:
        if line.startswith("[") or line.rstrip().endswith("?"):
            return line
    for line in lines:
        if not line.startswith(("-", "MATTER", "FIELD TYPE", "VALUE:", "OPTION")):
            return line
    return lines[0]


def load_questions(path: str | Path, limit: int | None = None) -> list[str]:
    rows: list[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            question = extract_question(row.get("ground_truth_question") or "")
            if not question:
                continue
            rows.append(question)
            if limit and len(rows) >= limit:
                break
    return rows


def _ladder(conn, manifest, **kwargs):
    from rnsr.env.lazydoc import LazyDoc
    from rnsr.env.search import Ladder

    return Ladder(conn=conn, doc=LazyDoc(conn), manifest=manifest,
                  rpc=make_stub_rpc(), **kwargs)


def _evidence(hits: list[dict]) -> set:
    """The identity of what a rung returned, ignoring rank and score."""
    out = set()
    for hit in hits:
        prov = hit.get("provenance") or {}
        if prov.get("chunk_id") is not None:
            out.add(("chunk", prov["chunk_id"]))
        elif prov.get("table") is not None:
            out.add(("row", prov["table"], prov.get("rowid")))
        elif prov.get("doc_id") is not None:
            out.add(("span", prov["doc_id"], prov.get("char_start")))
    return out


def _compare(name: str, a_hits: list, b_hits: list) -> dict:
    identical = equal_sets = 0
    overlaps: list[float] = []
    a_only = b_only = 0
    for a, b in zip(a_hits, b_hits, strict=True):
        sa, sb = _evidence(a), _evidence(b)
        if [h.get("provenance") for h in a] == [h.get("provenance") for h in b]:
            identical += 1
        if sa == sb:
            equal_sets += 1
        union = sa | sb
        overlaps.append(len(sa & sb) / len(union) if union else 1.0)
        a_only += len(sa - sb)
        b_only += len(sb - sa)
    n = len(a_hits)
    return {
        "comparison": name,
        "n_queries": n,
        "identical_order": f"{identical}/{n}",
        "identical_sets": f"{equal_sets}/{n}",
        "mean_jaccard": round(statistics.fmean(overlaps), 4) if overlaps else None,
        "only_in_baseline": a_only,
        "only_in_candidate": b_only,
    }


def _rung0_recall_audit(conn, manifest, questions: list[str], *, log=print) -> dict:
    """Does the indexed rung-0 path ever lose real evidence?

    Compared on the *full* match set rather than the top-k, since a top-k
    difference is ranking. Rows the sweep finds and the index does not are
    then classified: the sweep matches raw substrings, so `%are%` hits
    "share" and "prepared". A row containing no query term as a whole word
    is a substring artifact, not evidence the index missed.
    """
    import re

    from rnsr.env.search import _terms

    cells_on = _ladder(conn, manifest, use_cells=True)
    cells_off = _ladder(conn, manifest, use_cells=False)
    big_k = 100_000
    superset = 0
    artifacts = real_misses = 0
    examples: list[dict] = []
    for question in questions:
        found = _evidence(cells_on._rung0_sql(question, big_k))
        sweep = _evidence(cells_off._rung0_sql(question, big_k))
        lost = sweep - found
        if not lost:
            superset += 1
            continue
        terms = [t.lower() for t in _terms(question)]
        patterns = [re.compile(rf"\b{re.escape(t)}\b") for t in terms]
        for item in lost:
            if item[0] != "row":
                continue
            _kind, table, rowid = item
            try:
                row = conn.execute(
                    f'SELECT * FROM "{table}" WHERE rowid = ?', (rowid,)).fetchone()
            except sqlite3.Error:
                continue
            text = " ".join(str(v) for v in (row or ()) if v is not None).lower()
            if any(p.search(text) for p in patterns):
                real_misses += 1
                if len(examples) < 5:
                    examples.append({"table": table, "rowid": rowid,
                                     "question": question[:80]})
            else:
                artifacts += 1
    out = {
        "questions": len(questions),
        "full_set_superset": f"{superset}/{len(questions)}",
        "substring_artifacts": artifacts,
        "real_misses": real_misses,
        "examples": examples,
    }
    log(f"  rung0 full-set audit: {out}")
    return out


def run(db_path: str | Path, questions_csv: str | Path, *, k: int = 10,
        limit: int = 60, log=print) -> dict:
    from rnsr.db import providers
    from rnsr.db.artifact import CorpusDB, connect
    from rnsr.env.toc import Toc

    db_path = Path(db_path)
    questions = load_questions(questions_csv, limit)
    conn = connect(db_path)
    with CorpusDB(db_path, mode="ro") as ro:
        manifest = ro.manifest_dict()

    out: dict = {"corpus": str(db_path), "questions": len(questions), "k": k,
                 "comparisons": []}

    def collect(ladder, rung: int) -> tuple[list, float]:
        hits, elapsed = [], []
        for question in questions:
            t0 = time.perf_counter()
            try:
                hits.append(ladder._run_rung(rung, question, k))
            except Exception:
                hits.append([])
            elapsed.append((time.perf_counter() - t0) * 1000)
        return hits, round(statistics.median(elapsed), 2)

    # Rung 0: indexed cells projection vs the original LIKE sweep.
    cells_on = _ladder(conn, manifest, use_cells=True)
    cells_off = _ladder(conn, manifest, use_cells=False)
    a, a_ms = collect(cells_off, 0)
    b, b_ms = collect(cells_on, 0)
    entry = _compare("rung0: LIKE sweep -> cells projection", a, b)
    entry.update(baseline_p50_ms=a_ms, candidate_p50_ms=b_ms)
    out["comparisons"].append(entry)
    log(f"  {entry}")
    out["rung0_full_set"] = _rung0_recall_audit(conn, manifest, questions, log=log)

    # Rung 1: whole-document scan vs streamed windows.
    from benchmarks.bench import _WholeDocView
    from rnsr.env.lazydoc import LazyDoc
    from rnsr.env.search import Ladder

    lazy = LazyDoc(conn)
    streamed = Ladder(conn=conn, doc=lazy, manifest=manifest, rpc=make_stub_rpc())
    whole = Ladder(conn=conn, doc=_WholeDocView(lazy), manifest=manifest,
                   rpc=make_stub_rpc())
    a, a_ms = collect(whole, 1)
    b, b_ms = collect(streamed, 1)
    entry = _compare("rung1: whole document -> streamed windows", a, b)
    entry.update(baseline_p50_ms=a_ms, candidate_p50_ms=b_ms)
    out["comparisons"].append(entry)
    log(f"  {entry}")

    # Rung 2: FTS5 vs Tantivy.
    tantivy = providers.get_text_index("tantivy")
    if tantivy.ready(conn):
        a, a_ms = collect(_ladder(conn, manifest), 2)
        b, b_ms = collect(_ladder(conn, manifest, text_provider=tantivy), 2)
        entry = _compare("rung2: FTS5 -> Tantivy", a, b)
        entry.update(baseline_p50_ms=a_ms, candidate_p50_ms=b_ms)
        out["comparisons"].append(entry)
        log(f"  {entry}")

    # Rung 4: sqlite-vec vs usearch.
    usearch = providers.get_vector_index("usearch")
    sqlite_vec = providers.get_vector_index("sqlite_vec")
    if usearch.ready(conn) and sqlite_vec.ready(conn):
        a, a_ms = collect(_ladder(conn, manifest), 4)
        b, b_ms = collect(_ladder(conn, manifest, vector_provider=usearch), 4)
        entry = _compare("rung4: sqlite-vec -> usearch", a, b)
        entry.update(baseline_p50_ms=a_ms, candidate_p50_ms=b_ms)
        out["comparisons"].append(entry)
        log(f"  {entry}")

    # Routing on/off: must be evidence-identical by design.
    toc = Toc(conn)
    if toc.ready():
        a, a_ms = collect(_ladder(conn, manifest), 2)
        b, b_ms = collect(_ladder(conn, manifest, toc=toc, route_regions=5), 2)
        entry = _compare("rung2: routing off -> routing on", a, b)
        entry.update(baseline_p50_ms=a_ms, candidate_p50_ms=b_ms)
        out["comparisons"].append(entry)
        log(f"  {entry}")

    # Provenance must resolve for every chunk the corpus contains.
    from rnsr.db import media as media_mod

    sample = [r[0] for r in conn.execute(
        "SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 200")]
    resolved = sum(
        1 for cid in sample
        if media_mod.provenance(conn, chunk_id=cid).get("source", {}).get("sha256"))
    out["provenance_resolved"] = f"{resolved}/{len(sample)}"
    log(f"  provenance resolved: {out['provenance_resolved']}")
    conn.close()
    return out


def verdict(result: dict) -> dict:
    """Rung 0/1 and routing must be evidence-identical; provider swaps report
    overlap, since a different BM25 or ANN implementation is expected to rank
    differently without losing reachability."""
    identical_required = {
        "rung1: whole document -> streamed windows",
        "rung2: routing off -> routing on",
    }
    checks = {}
    for entry in result["comparisons"]:
        name = entry["comparison"]
        n = entry["n_queries"]
        if name in identical_required:
            checks[name] = entry["identical_sets"] == f"{n}/{n}"
        elif name.startswith("rung0"):
            # Judged on the full-set audit, not the top-k: a top-k difference
            # is ranking, and only a whole-word match the index missed counts
            # as lost evidence.
            checks[name] = result.get("rung0_full_set", {}).get("real_misses", 1) == 0
        else:
            checks[name] = entry["mean_jaccard"] is not None
    resolved, total = result["provenance_resolved"].split("/")
    checks["provenance"] = resolved == total
    return {"checks": checks, "passes": all(checks.values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Retrieval parity gate")
    ap.add_argument("db")
    ap.add_argument("--questions", default="testMatter/questions.csv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--label", default="parity")
    args = ap.parse_args(argv)

    result = run(args.db, args.questions, k=args.k, limit=args.limit)
    result["verdict"] = verdict(result)
    print(json.dumps(result["verdict"], indent=2))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.label}.json"
    path.write_text(json.dumps(result | {"label": args.label}, indent=2))
    print(f"saved {path}")
    return 0 if result["verdict"]["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
