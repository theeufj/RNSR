"""Stage gate measurements for the corpus-storage upgrade.

Measures the things the plan gates on: per-rung search latency, retrieval
recall against planted needles, peak RSS, and ingest throughput. Results
are written as JSON so stages are comparable (``compare`` renders a diff).

Rungs 3 and 5 are excluded: both are dominated by sub-LM round trips, so
they measure the provider's API latency rather than the storage layer.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

RESULTS_DIR = Path("bench-data/results")


def peak_rss_mb() -> float:
    """Process peak RSS. macOS reports bytes, Linux kilobytes."""
    import sys

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024


@dataclass
class Timing:
    name: str
    samples_ms: list[float] = field(default_factory=list)
    hits: list[int] = field(default_factory=list)
    errors: int = 0
    note: str = ""

    def add(self, ms: float, n_hits: int) -> None:
        self.samples_ms.append(ms)
        self.hits.append(n_hits)

    def summary(self) -> dict:
        if not self.samples_ms:
            return {"name": self.name, "n": 0, "errors": self.errors, "note": self.note}
        ordered = sorted(self.samples_ms)
        return {
            "name": self.name,
            "n": len(ordered),
            "p50_ms": round(statistics.median(ordered), 2),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 2),
            "mean_ms": round(statistics.fmean(ordered), 2),
            "max_ms": round(ordered[-1], 2),
            "mean_hits": round(statistics.fmean(self.hits), 2) if self.hits else 0,
            "zero_hit_queries": sum(1 for h in self.hits if h == 0),
            "errors": self.errors,
            "note": self.note,
        }


def load_needles(db_path: Path) -> list[dict]:
    sidecar = db_path.with_suffix(".needles.json")
    if not sidecar.exists():
        return []
    return json.loads(sidecar.read_text()).get("needles", [])


def corpus_stats(conn: sqlite3.Connection) -> dict:
    def one(sql: str, default=0):
        try:
            return conn.execute(sql).fetchone()[0]
        except sqlite3.Error:
            return default

    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    return {
        "n_docs": one("SELECT count(*) FROM documents"),
        "n_chunks": one("SELECT count(*) FROM chunks"),
        "n_pages": one("SELECT count(*) FROM doc_text"),
        "n_data_tables": sum(1 for t in tables if t.startswith("t_")),
        "n_sqlite_tables": len(tables),
        "text_chars": one("SELECT coalesce(sum(length(text)),0) FROM doc_text"),
        "has_vectors": any(t == "vec_chunks_fp32" for t in tables),
        "has_cells": any(t == "cells" for t in tables),
    }


def make_stub_rpc(embed_dim: int = 256, *, log_calls: list | None = None):
    """Stand-in for Child.rpc: serves 'log' and 'embed' without a provider."""
    from benchmarks.corpus_gen import topic_embedder

    embed = topic_embedder(embed_dim)

    def rpc(msg: dict):
        op = msg.get("op")
        if log_calls is not None:
            log_calls.append(op)
        if op == "embed":
            return {"vectors": embed(msg["texts"])}
        if op == "log":
            return {"ok": True}
        raise RuntimeError(f"stub rpc cannot serve op={op!r}")

    return rpc


def build_queries(needles: list[dict], *, limit: int = 25) -> list[dict]:
    """Needle queries (recall-checkable) plus generic topic queries (latency)."""
    from benchmarks.corpus_gen import TOPICS

    queries: list[dict] = []
    for n in needles[:limit]:
        queries.append({
            "query": n["token"],
            "kind": "needle_token",
            "expect_doc": n["doc_id"],
            "expect_table": n["table_name"],
        })
    for topic in TOPICS.values():
        vocab = topic["vocab"]
        queries.append({
            "query": f"{vocab[0]} {vocab[1]} obligations under the agreement",
            "kind": "topic_prose", "expect_doc": None, "expect_table": None,
        })
        section = topic["sections"][0]
        queries.append({
            "query": f"{section} {vocab[2]}",
            "kind": "topic_section", "expect_doc": None, "expect_table": None,
        })
    return queries


def _hit_doc_ids(hits: list[dict]) -> set[str]:
    out = set()
    for h in hits:
        doc = h.get("doc_id") or (h.get("provenance") or {}).get("doc_id")
        if doc:
            out.add(doc)
        table = h.get("table") or (h.get("provenance") or {}).get("table")
        if table:
            out.add(table)
    return out


def run_rung(ladder, rung: int, queries: list[dict], k: int, *,
             warmup: int = 1) -> tuple[Timing, dict]:
    timing = Timing(name=f"rung{rung}")
    found = 0
    checkable = 0
    for _ in range(warmup):
        try:
            ladder._run_rung(rung, queries[0]["query"], k)
        except Exception as exc:  # noqa: BLE001 — recorded, not raised
            timing.note = f"unavailable: {type(exc).__name__}: {exc}"[:200]
            return timing, {"recall": None}
    for q in queries:
        t0 = time.perf_counter()
        try:
            hits = ladder._run_rung(rung, q["query"], k)
        except Exception:  # noqa: BLE001
            timing.errors += 1
            continue
        timing.add((time.perf_counter() - t0) * 1000, len(hits))
        if q["expect_doc"]:
            checkable += 1
            ids = _hit_doc_ids(hits)
            if q["expect_doc"] in ids or (q["expect_table"] and q["expect_table"] in ids):
                found += 1
    recall = round(found / checkable, 4) if checkable else None
    return timing, {"recall": recall, "recall_checkable": checkable}


def knn_agreement(conn: sqlite3.Connection, queries: list[dict], k: int = 10,
                  *, embed_dim: int = 256, log=print) -> dict:
    """ANN top-k vs exact fp32 top-k overlap — the honest vector-quality metric.

    Needle-token recall is meaningless for vectors (a bare identifier carries
    no semantics for any embedder), so quality is measured as agreement with
    exhaustive search over the same vectors. This is the number Stage 2 and
    Stage 3 must not regress.
    """
    from benchmarks.corpus_gen import topic_embedder
    from rnsr.env.embeddings import EmbeddingStore

    try:
        store = EmbeddingStore(conn)
        if not store.ready():
            return {"note": "no vector cache"}
    except Exception as exc:  # noqa: BLE001
        return {"note": f"unavailable: {type(exc).__name__}: {exc}"[:160]}

    embed = topic_embedder(embed_dim)
    overlaps: list[float] = []
    ann_ms: list[float] = []
    exact_ms: list[float] = []
    for q in queries:
        vec = embed([q["query"]])[0]
        t0 = time.perf_counter()
        approx = store.knn(vec, k)
        ann_ms.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        exact = store.knn(vec, k, exact=True)
        exact_ms.append((time.perf_counter() - t0) * 1000)
        a = {cid for cid, _ in approx}
        b = {cid for cid, _ in exact}
        overlaps.append(len(a & b) / max(len(b), 1))
    return {
        "recall_at_k_vs_exact": round(statistics.fmean(overlaps), 4),
        "min_overlap": round(min(overlaps), 4),
        "ann_p50_ms": round(statistics.median(ann_ms), 2),
        "exact_p50_ms": round(statistics.median(exact_ms), 2),
        "speedup_vs_exact": round(statistics.median(exact_ms) / max(statistics.median(ann_ms), 1e-9), 2),
        "n_queries": len(queries),
    }


def bench_corpus(db_path: str | Path, *, k: int = 10, rungs=(0, 1, 2, 4),
                 label: str = "baseline", queries_limit: int = 25,
                 log=print) -> dict:
    from rnsr.db.artifact import CorpusDB
    from rnsr.env.lazydoc import LazyDoc
    from rnsr.env.search import Ladder

    db_path = Path(db_path)
    needles = load_needles(db_path)
    queries = build_queries(needles, limit=queries_limit)

    with CorpusDB(db_path, mode="ro") as ro:
        manifest = ro.manifest_dict()
    conn = sqlite3.connect(str(db_path))
    stats = corpus_stats(conn)
    log(f"corpus: {stats}")
    log(f"queries: {len(queries)} ({sum(1 for q in queries if q['expect_doc'])} recall-checkable)")

    gc.collect()
    rss_before = peak_rss_mb()
    doc = LazyDoc(conn)
    ladder = Ladder(conn=conn, doc=doc, manifest=manifest, rpc=make_stub_rpc())

    out: dict = {
        "label": label,
        "corpus": str(db_path),
        "corpus_size_bytes": db_path.stat().st_size,
        "stats": stats,
        "k": k,
        "n_queries": len(queries),
        "rungs": {},
        "rss_start_mb": round(rss_before, 1),
    }
    for rung in rungs:
        timing, extra = run_rung(ladder, rung, queries, k)
        entry = timing.summary() | extra
        entry["peak_rss_mb_after"] = round(peak_rss_mb(), 1)
        out["rungs"][f"rung{rung}"] = entry
        log(f"  {entry}")
    if stats["has_vectors"]:
        out["vector_quality"] = knn_agreement(conn, queries, k, log=log)
        log(f"  vectors: {out['vector_quality']}")
    out["peak_rss_mb"] = round(peak_rss_mb(), 1)
    conn.close()
    return out


def bench_ingest(*, n_docs: int = 500, scale: str | None = None,
                 tmp_db: str | Path = "bench-data/_ingest_bench.db", log=print) -> dict:
    """Ingest throughput through the real write path (no PDF parsing)."""
    from benchmarks.corpus_gen import SCALES, generate

    kwargs = dict(SCALES[scale]) if scale else {"n_docs": n_docs, "pages_per_doc": 4,
                                                "tables_per_doc": 2}
    if not scale:
        kwargs["n_docs"] = n_docs
    tmp_db = Path(tmp_db)
    result = generate(tmp_db, progress_every=0, log=log, **kwargs)
    summary = result.summary()
    secs = max(result.build_seconds, 1e-9)
    summary["docs_per_second"] = round(result.n_docs / secs, 1)
    summary["chunks_per_second"] = round(result.n_chunks / secs, 1)
    summary["projected_100k_docs_minutes"] = round((100_000 / (result.n_docs / secs)) / 60, 1)
    tmp_db.unlink(missing_ok=True)
    tmp_db.with_suffix(".needles.json").unlink(missing_ok=True)
    log(f"  ingest: {summary}")
    return summary


def bench_providers(db_path: str | Path, *, k: int = 10, embed_dim: int = 256,
                    queries_limit: int = 25, log=print) -> dict:
    """Compare rung-2 and rung-4 providers on one corpus.

    Text providers are compared on latency, needle recall, and agreement with
    the FTS5 baseline. Vector providers are compared on latency and recall
    against exhaustive fp32 search over the same vectors — the providers share
    one fp32 store precisely so this comparison is apples to apples.
    """
    from benchmarks.corpus_gen import topic_embedder
    from rnsr.db import providers

    db_path = Path(db_path)
    needles = load_needles(db_path)
    queries = build_queries(needles, limit=queries_limit)
    conn = sqlite3.connect(str(db_path))
    out: dict = {"corpus": str(db_path), "stats": corpus_stats(conn), "k": k,
                 "text": {}, "vector": {}}

    baseline_ids: dict[str, set[int]] = {}
    for name in ("fts5", "tantivy"):
        provider = providers.get_text_index(name)
        if not provider.ready(conn):
            out["text"][name] = {"note": "not built"}
            continue
        samples, recall_found, checkable, agree = [], 0, 0, []
        for q in queries:
            t0 = time.perf_counter()
            hits = provider.search(conn, q["query"], k)
            samples.append((time.perf_counter() - t0) * 1000)
            ids = {h["chunk_id"] for h in hits}
            if name == "fts5":
                baseline_ids[q["query"]] = ids
            elif q["query"] in baseline_ids:
                base = baseline_ids[q["query"]]
                agree.append(len(ids & base) / max(len(base), 1))
            if q["expect_doc"]:
                checkable += 1
                if any(h["doc_id"] == q["expect_doc"] for h in hits):
                    recall_found += 1
        entry = {
            "p50_ms": round(statistics.median(samples), 2),
            "p95_ms": round(sorted(samples)[min(len(samples) - 1,
                                                int(len(samples) * 0.95))], 2),
            "needle_recall": round(recall_found / checkable, 4) if checkable else None,
        }
        if agree:
            entry["agreement_with_fts5"] = round(statistics.fmean(agree), 4)
        side = providers.sidecar_dir(conn)
        if name == "tantivy" and side and (side / "tantivy").exists():
            entry["index_bytes"] = sum(
                p.stat().st_size for p in (side / "tantivy").rglob("*") if p.is_file())
        out["text"][name] = entry
        log(f"  text/{name}: {entry}")

    embed = topic_embedder(embed_dim)
    vectors = [embed([q["query"]])[0] for q in queries]
    exact_cache: list[set[int]] = []
    sv = providers.get_vector_index("sqlite_vec")
    if sv.ready(conn):
        exact_ms = []
        for v in vectors:
            t0 = time.perf_counter()
            exact_cache.append({cid for cid, _ in sv.knn(conn, v, k, exact=True)})
            exact_ms.append((time.perf_counter() - t0) * 1000)
        out["vector"]["exact_fp32"] = {"p50_ms": round(statistics.median(exact_ms), 2)}
        log(f"  vector/exact: {out['vector']['exact_fp32']}")

    for name in ("sqlite_vec", "usearch"):
        provider = providers.get_vector_index(name)
        if not provider.ready(conn):
            out["vector"][name] = {"note": "not built"}
            continue
        samples, overlaps = [], []
        for i, v in enumerate(vectors):
            t0 = time.perf_counter()
            hits = provider.knn(conn, v, k)
            samples.append((time.perf_counter() - t0) * 1000)
            if i < len(exact_cache):
                overlaps.append(len({c for c, _ in hits} & exact_cache[i])
                                / max(len(exact_cache[i]), 1))
        entry = {
            "p50_ms": round(statistics.median(samples), 2),
            "p95_ms": round(sorted(samples)[min(len(samples) - 1,
                                                int(len(samples) * 0.95))], 2),
            "recall_at_k_vs_exact": round(statistics.fmean(overlaps), 4) if overlaps else None,
            "min_overlap": round(min(overlaps), 4) if overlaps else None,
        }
        if out["vector"].get("exact_fp32"):
            entry["speedup_vs_exact"] = round(
                out["vector"]["exact_fp32"]["p50_ms"] / max(entry["p50_ms"], 1e-9), 2)
        side = providers.sidecar_dir(conn)
        if name == "usearch" and side and (side / "vectors.usearch").exists():
            entry["index_bytes"] = (side / "vectors.usearch").stat().st_size
        out["vector"][name] = entry
        log(f"  vector/{name}: {entry}")

    conn.close()
    return out


class _WholeDocView(dict):
    """A `doc` mapping without ``windows``, forcing whole-document scanning.

    Used to measure what page streaming actually buys; it deliberately
    reproduces the pre-upgrade memory profile.
    """

    def __init__(self, lazy):
        super().__init__()
        self._lazy = lazy

    def __iter__(self):
        return iter(self._lazy)

    def __len__(self):
        return len(self._lazy)

    def __getitem__(self, key):
        return self._lazy[key]

    def items(self):
        for doc_id in self._lazy:
            yield doc_id, self._lazy[doc_id]


def bench_rung1_memory(db_path: str | Path, *, mode: str = "streaming",
                       k: int = 10, cache_mb: float = 256.0,
                       stream_threshold_kb: int = 1024,
                       cache_docs: int | None = None, log=print) -> dict:
    """Peak RSS and latency for rung 1 under one scanning strategy.

    Run in a fresh process per mode: ru_maxrss is a monotonic high-water
    mark, so two modes in one process cannot be distinguished.

    `cache_docs` reproduces the pre-upgrade count-based cache, whose size in
    bytes is unbounded (32 documents of any size).
    """
    from rnsr.db.artifact import CorpusDB
    from rnsr.env.lazydoc import LazyDoc
    from rnsr.env.search import Ladder

    db_path = Path(db_path)
    queries = build_queries(load_needles(db_path))
    with CorpusDB(db_path, mode="ro") as ro:
        manifest = ro.manifest_dict()
    conn = sqlite3.connect(str(db_path))
    lazy = LazyDoc(conn, cache_docs,
                   cache_bytes=int(cache_mb * 1024 * 1024) if cache_docs is None
                   else 1 << 62,
                   stream_threshold=stream_threshold_kb * 1024)
    doc = lazy if mode == "streaming" else _WholeDocView(lazy)

    gc.collect()
    baseline = peak_rss_mb()
    ladder = Ladder(conn=conn, doc=doc, manifest=manifest, rpc=make_stub_rpc())
    samples = []
    for q in queries:
        t0 = time.perf_counter()
        ladder._run_rung(1, q["query"], k)
        samples.append((time.perf_counter() - t0) * 1000)
    peak = peak_rss_mb()
    cache = lazy.cache_stats()
    conn.close()
    out = {
        "mode": mode,
        "corpus": str(db_path),
        "cache_policy": (f"{cache_docs} docs (count-based)" if cache_docs is not None
                         else f"{cache_mb:g} MB (byte-budgeted)"),
        "stream_threshold_kb": stream_threshold_kb,
        "n_queries": len(samples),
        "rss_before_mb": round(baseline, 1),
        "peak_rss_mb": round(peak, 1),
        "rss_growth_mb": round(peak - baseline, 1),
        "cache_resident_mb": round(cache["bytes_resident"] / (1024 * 1024), 1),
        "cache_documents": cache["documents_resident"],
        "p50_ms": round(statistics.median(samples), 2),
        "max_ms": round(max(samples), 2),
    }
    log(json.dumps(out))
    return out


def bench_scaling(doc_counts: list[int], *, tables_per_doc: int = 2,
                  build_cells: bool = False,
                  tmp_db: str | Path = "bench-data/_scaling.db", log=print) -> dict:
    """Ingest throughput vs corpus size.

    Isolates the cost of the dynamic ``t_*`` schema: every document adds
    ``tables_per_doc`` CREATE TABLE statements plus three triggers each, and
    SQLite reparses the schema as sqlite_master grows, so throughput falls as
    the table count rises. Run with tables_per_doc=0 to see the text-only rate.
    """
    from benchmarks.corpus_gen import generate

    tmp_db = Path(tmp_db)
    points = []
    for n in doc_counts:
        tmp_db.unlink(missing_ok=True)
        result = generate(tmp_db, n_docs=n, pages_per_doc=4,
                          tables_per_doc=tables_per_doc, build_cells=build_cells,
                          progress_every=0, log=lambda *_: None)
        rate = result.n_docs / max(result.build_seconds, 1e-9)
        points.append({
            "n_docs": n,
            "n_tables": result.n_tables,
            "seconds": round(result.build_seconds, 2),
            "docs_per_second": round(rate, 1),
            "projected_100k_minutes": round((100_000 / rate) / 60, 1),
        })
        log(f"  {points[-1]}")
    tmp_db.unlink(missing_ok=True)
    tmp_db.with_suffix(".needles.json").unlink(missing_ok=True)
    return {"tables_per_doc": tables_per_doc, "build_cells": build_cells,
            "points": points}


def save(result: dict, label: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{label}.json"
    path.write_text(json.dumps(result, indent=2))
    return path


def render_markdown(result: dict) -> str:
    lines = [f"### {result.get('label', '?')} — {result.get('corpus', '')}"]
    s = result.get("stats", {})
    lines.append(
        f"corpus: {s.get('n_docs')} docs · {s.get('n_chunks')} chunks · "
        f"{s.get('n_data_tables')} data tables · "
        f"{round(result.get('corpus_size_bytes', 0) / 1e6, 1)} MB · "
        f"peak RSS {result.get('peak_rss_mb')} MB")
    lines.append("")
    lines.append("| rung | p50 ms | p95 ms | max ms | mean hits | zero-hit | recall | note |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, r in result.get("rungs", {}).items():
        lines.append(
            f"| {name} | {r.get('p50_ms', '-')} | {r.get('p95_ms', '-')} | "
            f"{r.get('max_ms', '-')} | {r.get('mean_hits', '-')} | "
            f"{r.get('zero_hit_queries', '-')} | {r.get('recall', '-')} | "
            f"{r.get('note', '')} |")
    vq = result.get("vector_quality")
    if vq:
        lines.append("")
        lines.append(f"vectors (ANN vs exact): {json.dumps(vq)}")
    return "\n".join(lines)


def compare(labels: list[str]) -> str:
    loaded = []
    for label in labels:
        path = RESULTS_DIR / f"{label}.json"
        if not path.exists():
            raise SystemExit(f"no result file: {path}")
        loaded.append(json.loads(path.read_text()))
    rung_names = sorted({r for res in loaded for r in res.get("rungs", {})})
    header = "| rung | metric | " + " | ".join(res["label"] for res in loaded) + " |"
    sep = "|---" * (len(loaded) + 2) + "|"
    lines = [header, sep]
    for rung in rung_names:
        for metric in ("p50_ms", "p95_ms", "recall", "mean_hits"):
            cells = []
            for res in loaded:
                cells.append(str(res.get("rungs", {}).get(rung, {}).get(metric, "-")))
            lines.append(f"| {rung} | {metric} | " + " | ".join(cells) + " |")
    lines.append("| - | peak_rss_mb | " +
                 " | ".join(str(res.get("peak_rss_mb", "-")) for res in loaded) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Corpus storage benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("query", help="benchmark search rungs on a corpus")
    q.add_argument("db")
    q.add_argument("--label", default="baseline")
    q.add_argument("--k", type=int, default=10)
    q.add_argument("--rungs", default="0,1,2,4")
    q.add_argument("--queries", type=int, default=25)

    i = sub.add_parser("ingest", help="benchmark ingest throughput")
    i.add_argument("--docs", type=int, default=500)
    i.add_argument("--scale", default=None)
    i.add_argument("--label", default="ingest")

    s = sub.add_parser("scaling", help="ingest throughput vs corpus size")
    s.add_argument("--docs", default="500,1000,2000,4000")
    s.add_argument("--tables-per-doc", type=int, default=2)
    s.add_argument("--cells", action="store_true", help="build the cells projection too")
    s.add_argument("--label", default="scaling")

    p = sub.add_parser("providers", help="compare rung-2/rung-4 index providers")
    p.add_argument("db")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--queries", type=int, default=25)
    p.add_argument("--label", default="providers")

    m = sub.add_parser("memory", help="rung-1 peak RSS under one scan strategy")
    m.add_argument("db")
    m.add_argument("--mode", choices=("streaming", "whole"), default="streaming")
    m.add_argument("--cache-mb", type=float, default=256.0)
    m.add_argument("--cache-docs", type=int, default=None,
                   help="pre-upgrade count-based cache (byte size unbounded)")
    m.add_argument("--stream-threshold-kb", type=int, default=1024)
    m.add_argument("--label", default=None)

    c = sub.add_parser("compare", help="diff saved result labels")
    c.add_argument("labels", nargs="+")

    args = ap.parse_args(argv)
    if args.cmd == "query":
        rungs = tuple(int(x) for x in args.rungs.split(",") if x.strip())
        result = bench_corpus(args.db, k=args.k, rungs=rungs, label=args.label,
                              queries_limit=args.queries)
        path = save(result, args.label)
        print("\n" + render_markdown(result))
        print(f"\nsaved {path}")
    elif args.cmd == "ingest":
        result = bench_ingest(n_docs=args.docs, scale=args.scale)
        path = save({"label": args.label, "ingest": result}, args.label)
        print(f"saved {path}")
    elif args.cmd == "providers":
        result = bench_providers(args.db, k=args.k, embed_dim=args.dim,
                                 queries_limit=args.queries)
        print(f"\nsaved {save(result | {'label': args.label}, args.label)}")
    elif args.cmd == "memory":
        result = bench_rung1_memory(args.db, mode=args.mode, cache_mb=args.cache_mb,
                                    cache_docs=args.cache_docs,
                                    stream_threshold_kb=args.stream_threshold_kb)
        if args.label:
            save(result, args.label)
    elif args.cmd == "scaling":
        counts = [int(x) for x in args.docs.split(",") if x.strip()]
        result = bench_scaling(counts, tables_per_doc=args.tables_per_doc,
                               build_cells=args.cells)
        path = save({"label": args.label, "scaling": result}, args.label)
        print(f"saved {path}")
    else:
        print(compare(args.labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
