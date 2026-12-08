"""Stage 3 go/no-go: does TOC routing hold recall against flat retrieval?

The plan's threshold is recall within ~1% of flat search at target scale.
Two things are measured, because routing can be used two ways:

* **Reordering** (what the ladder actually does): rungs 2/4 run unchanged and
  the TOC reprioritizes the hits. Recall cannot change by construction, so
  the question is whether the *rank* of the true answer improves.
* **Pruning** (what routing would have to become to be fast): search only the
  top-N regions. This is where recall can be lost, so it is measured
  explicitly rather than assumed safe — the number decides whether pruning is
  ever allowed to ship.

Also reported: routing selectivity (what fraction of the corpus the top-N
regions cover), which bounds the speedup pruning could ever buy.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from benchmarks.bench import RESULTS_DIR, build_queries, load_needles, make_stub_rpc
from benchmarks.corpus_gen import TOPICS, topic_embedder


def _rank_of(hits: list[dict], doc_id: str) -> int | None:
    for i, hit in enumerate(hits, start=1):
        if hit.get("doc_id") == doc_id:
            return i
    return None


def ambiguous_queries(needles: list[dict], limit: int) -> list[dict]:
    """Queries whose answer is *not* trivially top-ranked.

    A planted-token query ranks its own document first under any retrieval
    method, so reordering has nothing to improve and the measurement is
    vacuous. These ask for the needle's document using only its topic and
    section vocabulary — wording that thousands of documents match — which is
    the case where knowing *where* to look should matter.
    """
    out = []
    for needle in needles[:limit]:
        topic = TOPICS.get(needle["topic"])
        if topic is None:
            continue
        vocab = " ".join(topic["vocab"][:4])
        out.append({
            "query": f"{topic['sections'][0]} {vocab} settlement amount",
            "kind": "ambiguous",
            "expect_doc": needle["doc_id"],
            "expect_table": needle["table_name"],
        })
    return out


def run(db_path: str | Path, *, k: int = 10, regions: int = 5, dim: int = 256,
        queries_limit: int = 40, log=print) -> dict:
    import sqlite3

    from rnsr.db.artifact import CorpusDB
    from rnsr.env.lazydoc import LazyDoc
    from rnsr.env.search import Ladder
    from rnsr.env.toc import Toc

    db_path = Path(db_path)
    needles = load_needles(db_path)
    exact = [q for q in build_queries(needles, limit=queries_limit) if q["expect_doc"]]
    ambiguous = ambiguous_queries(needles, queries_limit)
    if not exact:
        raise SystemExit("no recall-checkable queries: corpus has no needle sidecar")

    conn = sqlite3.connect(str(db_path))
    with CorpusDB(db_path, mode="ro") as ro:
        manifest = ro.manifest_dict()
    embed = topic_embedder(dim)
    toc = Toc(conn, embed_fn=embed)
    if not toc.ready():
        raise SystemExit(f"no TOC on {db_path}: run `rnsr upgrade --toc` first")

    doc = LazyDoc(conn)
    rpc = make_stub_rpc(dim)
    flat = Ladder(conn=conn, doc=doc, manifest=manifest, rpc=rpc)
    routed = Ladder(conn=conn, doc=doc, manifest=manifest, rpc=rpc,
                    toc=toc, route_regions=regions)

    out: dict = {
        "corpus": str(db_path), "k": k, "regions": regions,
        "n_exact_queries": len(exact), "n_ambiguous_queries": len(ambiguous),
        "toc": toc.stats(),
    }

    # --- reordering: recall must be identical, rank should improve ---------
    for kind, query_set in (("exact", exact), ("ambiguous", ambiguous)):
        if not query_set:
            continue
        for rung in (2, 4):
            flat_hits, routed_hits = [], []
            flat_found = routed_found = 0
            flat_ranks: list[int] = []
            routed_ranks: list[int] = []
            flat_ms: list[float] = []
            routed_ms: list[float] = []
            for q in query_set:
                t0 = time.perf_counter()
                a = flat._run_rung(rung, q["query"], k)
                flat_ms.append((time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter()
                b = routed._run_rung(rung, q["query"], k)
                routed_ms.append((time.perf_counter() - t0) * 1000)
                flat_hits.append({h["provenance"].get("chunk_id") for h in a})
                routed_hits.append({h["provenance"].get("chunk_id") for h in b})
                ra, rb = _rank_of(a, q["expect_doc"]), _rank_of(b, q["expect_doc"])
                if ra:
                    flat_found += 1
                    flat_ranks.append(ra)
                if rb:
                    routed_found += 1
                    routed_ranks.append(rb)
            identical = sum(a == b for a, b in zip(flat_hits, routed_hits, strict=True))
            key = f"rung{rung}_{kind}"
            out[key] = {
                "n": len(query_set),
                "flat_recall": round(flat_found / len(query_set), 4),
                "routed_recall": round(routed_found / len(query_set), 4),
                "recall_delta": round((routed_found - flat_found) / len(query_set), 4),
                "same_result_set": f"{identical}/{len(query_set)}",
                "flat_mean_rank": round(statistics.fmean(flat_ranks), 2) if flat_ranks else None,
                "routed_mean_rank": round(statistics.fmean(routed_ranks), 2) if routed_ranks else None,
                "flat_p50_ms": round(statistics.median(flat_ms), 2),
                "routed_p50_ms": round(statistics.median(routed_ms), 2),
            }
            log(f"  {key}: {out[key]}")

    # --- pruning: the unsafe variant, measured rather than assumed ---------
    # Granularity is measured at both levels because the right one depends on
    # corpus shape: with 5,000 documents of 4 single-chunk sections each, any
    # small top-N of sections covers a negligible slice of the corpus, while
    # document-level regions are the meaningful unit. The reverse holds for a
    # few very large documents.
    prune: dict = {}
    for level, level_name in ((1, "document"), (2, "section")):
        ranked_cache = {q["query"]: toc._score_regions(q["query"], level=level)
                        for q in exact + ambiguous}
        n_regions_total = len(ranked_cache[exact[0]["query"]])
        for n_regions in (1, 5, 25, 100):
            if n_regions > n_regions_total:
                continue
            found = 0
            covered: list[float] = []
            for q in exact:
                ranked = ranked_cache[q["query"]]
                total_chunks = sum(r.n_chunks for r in ranked) or 1
                top = ranked[:n_regions]
                covered.append(sum(r.n_chunks for r in top) / total_chunks)
                if any(r.doc_id == q["expect_doc"] for r in top):
                    found += 1
            key = f"{level_name}_top{n_regions}"
            prune[key] = {
                "n_regions_available": n_regions_total,
                "needle_doc_recall": round(found / len(exact), 4),
                "corpus_fraction_searched": round(statistics.fmean(covered), 5),
            }
            log(f"  prune {key}: {prune[key]}")
    out["pruning"] = prune

    # --- routing as a manifest replacement --------------------------------
    outline = toc.outline()
    out["manifest_replacement"] = {
        "outline_rows": len(outline),
        "outline_chars": len(json.dumps(outline)),
        "manifest_chars": len(json.dumps(manifest, default=str)),
    }
    log(f"  manifest replacement: {out['manifest_replacement']}")
    conn.close()
    return out


def verdict(result: dict, *, threshold: float = 0.01) -> dict:
    """Apply the plan's gate: recall within ~1% of flat."""
    reorder_keys = [key for key in result
                    if key.startswith("rung") and ("_exact" in key or "_ambiguous" in key)]
    deltas = [result[key]["recall_delta"] for key in reorder_keys]
    worst = min(deltas) if deltas else 0.0
    rank_gain = {
        key: (result[key]["flat_mean_rank"], result[key]["routed_mean_rank"])
        for key in reorder_keys
        if result[key]["flat_mean_rank"] and result[key]["routed_mean_rank"]
    }
    prune = result.get("pruning", {})
    best_prune = None
    for key, entry in prune.items():
        recall = entry.get("needle_doc_recall", 0)
        if recall >= 1.0 - threshold:
            fraction = entry["corpus_fraction_searched"]
            if best_prune is None or fraction < best_prune[1]["corpus_fraction_searched"]:
                best_prune = (key, entry)
    return {
        "reorder_worst_recall_delta": worst,
        "reorder_passes": worst >= -threshold,
        "mean_rank_flat_vs_routed": rank_gain,
        "best_lossless_pruning": (
            {"config": best_prune[0], **best_prune[1]} if best_prune else None),
        "prune_passes": best_prune is not None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TOC routing recall ablation")
    ap.add_argument("db")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--regions", type=int, default=5)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--label", default="stage3-toc-ablation")
    args = ap.parse_args(argv)

    result = run(args.db, k=args.k, regions=args.regions, dim=args.dim,
                 queries_limit=args.queries)
    result["verdict"] = verdict(result)
    print(json.dumps(result["verdict"], indent=2))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.label}.json"
    path.write_text(json.dumps(result | {"label": args.label}, indent=2))
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
