"""Hierarchical table of contents with region routing (Stage 3 spike).

A corpus of 100k documents has no navigable structure: the manifest already
dominates per-query input cost at 100 documents, and every search rung scans
the whole corpus regardless of where the answer could plausibly be. The TOC
gives the corpus an addressable shape, built from the ``heading_path`` the
chunker already records:

    corpus > document > section (heading path) > chunk span

Each node carries routing signatures computed at build time:

* a **centroid** of its chunks' embeddings (when a vector cache exists),
* a **lexical signature** of its distinctive terms,
* the chunk-id span and document it covers.

Two things use this. The agent gets ``route(query)`` and a queryable ``toc``
table, so it can navigate deliberately ("the make-good clause is in the
leases section of matter 7") instead of guessing search terms. The ladder can
scope rungs 2 and 4 to the regions a query routes to.

**Routing reprioritizes; it never removes.** A region that scores badly is
ranked last, not excluded, and the exhaustive rungs stay reachable. Pruning
would be a query-time eviction mechanism, and needles look unimportant right
up until someone asks for them (spec section 1, commitment 4). The cost of
that choice is that routing buys ordering quality rather than raw speed —
which is exactly what the Stage 3 ablation measures.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
from collections import Counter
from dataclasses import dataclass, field

TOC_DDL = """
CREATE TABLE IF NOT EXISTS toc_nodes (
    node_id      INTEGER PRIMARY KEY,
    parent_id    INTEGER REFERENCES toc_nodes(node_id),
    level        INTEGER NOT NULL,      -- 0 corpus, 1 document, 2+ section
    label        TEXT NOT NULL,
    doc_id       TEXT,
    heading_path TEXT,
    chunk_lo     INTEGER,               -- inclusive chunk_id span
    chunk_hi     INTEGER,
    n_chunks     INTEGER NOT NULL DEFAULT 0,
    n_tables     INTEGER NOT NULL DEFAULT 0,
    terms_json   TEXT,                  -- lexical signature: {term: weight}
    centroid     BLOB,                  -- packed fp32 mean of chunk embeddings
    stats_json   TEXT                   -- rolled-up numeric ranges under this node
);

CREATE INDEX IF NOT EXISTS toc_parent ON toc_nodes(parent_id);
CREATE INDEX IF NOT EXISTS toc_doc    ON toc_nodes(doc_id);
CREATE INDEX IF NOT EXISTS toc_level  ON toc_nodes(level);

CREATE TABLE IF NOT EXISTS toc_chunks (
    chunk_id INTEGER PRIMARY KEY,
    node_id  INTEGER NOT NULL REFERENCES toc_nodes(node_id)
);

CREATE INDEX IF NOT EXISTS toc_chunks_node ON toc_chunks(node_id);
"""

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_STOP = frozenset([
    "the", "and", "for", "was", "were", "with", "what", "which", "how", "many",
    "much", "does", "did", "this", "that", "from", "have", "has", "had", "are",
    "not", "but", "all", "any", "its", "their", "his", "her", "our", "your",
    "they", "them", "then", "than", "into", "over", "under", "between",
    "during", "per", "each", "other", "more", "most", "such", "shall", "may",
    "will", "can", "could", "would", "should", "must", "been", "being", "also",
    "very", "upon", "within", "without",
])


def _terms(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text) if t.lower() not in _STOP]


@dataclass
class Region:
    node_id: int
    label: str
    doc_id: str | None
    heading_path: str | None
    level: int
    n_chunks: int
    score: float = 0.0
    reasons: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"node_id": self.node_id, "label": self.label, "doc_id": self.doc_id,
                "heading_path": self.heading_path, "level": self.level,
                "n_chunks": self.n_chunks, "score": round(self.score, 4),
                "why": self.reasons}


class Toc:
    """Build, query, and route over the corpus table of contents."""

    def __init__(self, conn: sqlite3.Connection, *, embed_fn=None):
        self.conn = conn
        self.embed_fn = embed_fn
        self._nodes: list[dict] | None = None
        self._centroids: tuple | None = None

    # --- build ------------------------------------------------------------

    def ready(self) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='toc_nodes'"
        ).fetchone()
        if not row:
            return False
        return bool(self.conn.execute("SELECT 1 FROM toc_nodes LIMIT 1").fetchone())

    def build(self, *, top_terms: int = 24, log=None) -> dict:
        """(Re)build the TOC from chunks, heading paths, and any vector cache."""
        self.conn.executescript(TOC_DDL)
        self.conn.execute("DELETE FROM toc_chunks")
        self.conn.execute("DELETE FROM toc_nodes")
        self._nodes = None

        cur = self.conn.execute(
            "INSERT INTO toc_nodes (parent_id, level, label, doc_id, heading_path, "
            "n_chunks) VALUES (NULL, 0, 'corpus', NULL, NULL, 0)")
        root = cur.lastrowid

        docs = [r[0] for r in self.conn.execute(
            "SELECT doc_id FROM documents ORDER BY doc_id")]
        n_sections = 0
        for i, doc_id in enumerate(docs, start=1):
            doc_node = self.conn.execute(
                "INSERT INTO toc_nodes (parent_id, level, label, doc_id, heading_path, "
                "n_chunks) VALUES (?, 1, ?, ?, NULL, 0)", (root, doc_id, doc_id)
            ).lastrowid
            sections: dict[str | None, list[tuple]] = {}
            for chunk_id, heading_path, text in self.conn.execute(
                    "SELECT chunk_id, heading_path, text FROM chunks "
                    "WHERE doc_id = ? ORDER BY chunk_id", (doc_id,)):
                sections.setdefault(heading_path, []).append((chunk_id, text))
            for heading_path, rows in sections.items():
                label = heading_path or "(no heading)"
                node = self.conn.execute(
                    "INSERT INTO toc_nodes (parent_id, level, label, doc_id, "
                    "heading_path, chunk_lo, chunk_hi, n_chunks, terms_json) "
                    "VALUES (?, 2, ?, ?, ?, ?, ?, ?, ?)",
                    (doc_node, label, doc_id, heading_path,
                     rows[0][0], rows[-1][0], len(rows),
                     json.dumps(self._signature(rows, top_terms)))
                ).lastrowid
                self.conn.executemany(
                    "INSERT OR REPLACE INTO toc_chunks (chunk_id, node_id) VALUES (?, ?)",
                    [(chunk_id, node) for chunk_id, _ in rows])
                n_sections += 1
            if log and i % 500 == 0:
                self.conn.commit()
                log(f"  toc: {i}/{len(docs)} documents · {n_sections} sections")

        self._rollup()
        centroids = self._build_centroids(log=log)
        self.conn.commit()
        return {"documents": len(docs), "sections": n_sections,
                "nodes": self.conn.execute(
                    "SELECT count(*) FROM toc_nodes").fetchone()[0],
                "centroids": centroids}

    def _signature(self, rows: list[tuple], top_terms: int) -> dict:
        counts: Counter[str] = Counter()
        for _chunk_id, text in rows:
            counts.update(_terms(text or ""))
        total = sum(counts.values()) or 1
        return {term: round(n / total, 5)
                for term, n in counts.most_common(top_terms)}

    def _rollup(self) -> None:
        """Propagate chunk counts, spans, and terms up to documents and corpus."""
        for level in (1, 0):
            for node_id, in self.conn.execute(
                    "SELECT node_id FROM toc_nodes WHERE level = ?", (level,)).fetchall():
                agg = self.conn.execute(
                    "SELECT coalesce(sum(n_chunks),0), min(chunk_lo), max(chunk_hi) "
                    "FROM toc_nodes WHERE parent_id = ?", (node_id,)).fetchone()
                terms: Counter[str] = Counter()
                for (raw,) in self.conn.execute(
                        "SELECT terms_json FROM toc_nodes WHERE parent_id = ?",
                        (node_id,)):
                    if raw:
                        for term, weight in json.loads(raw).items():
                            terms[term] += weight
                top = dict(sorted(terms.items(), key=lambda kv: -kv[1])[:32])
                self.conn.execute(
                    "UPDATE toc_nodes SET n_chunks = ?, chunk_lo = ?, chunk_hi = ?, "
                    "terms_json = ? WHERE node_id = ?",
                    (agg[0], agg[1], agg[2],
                     json.dumps({k: round(v, 5) for k, v in top.items()}), node_id))
        # Numeric ranges of extracted tables, per document node.
        for node_id, doc_id in self.conn.execute(
                "SELECT node_id, doc_id FROM toc_nodes WHERE level = 1").fetchall():
            ranges: dict[str, dict] = {}
            n_tables = 0
            for raw, in self.conn.execute(
                    "SELECT stats_json FROM manifest_tables WHERE doc_id = ?", (doc_id,)):
                n_tables += 1
                if not raw:
                    continue
                for col, entry in json.loads(raw).items():
                    lo, hi = entry.get("min"), entry.get("max")
                    if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
                        continue
                    cur = ranges.setdefault(col, {"min": lo, "max": hi})
                    cur["min"] = min(cur["min"], lo)
                    cur["max"] = max(cur["max"], hi)
            self.conn.execute(
                "UPDATE toc_nodes SET n_tables = ?, stats_json = ? WHERE node_id = ?",
                (n_tables, json.dumps(ranges) if ranges else None, node_id))

    def _build_centroids(self, *, log=None) -> int:
        """Mean embedding per section node, from the existing fp32 cache."""
        has_vectors = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks_fp32'").fetchone()
        if not has_vectors:
            return 0
        import numpy as np

        written = 0
        rows = self.conn.execute(
            "SELECT c.node_id, v.embedding FROM toc_chunks c "
            "JOIN vec_chunks_fp32 v ON v.chunk_id = c.chunk_id "
            "ORDER BY c.node_id").fetchall()
        current: int | None = None
        acc: list = []

        def flush(node_id: int, vectors: list) -> None:
            nonlocal written
            if not vectors:
                return
            mean = np.mean(np.stack(vectors), axis=0)
            norm = float(np.linalg.norm(mean))
            if norm:
                mean = mean / norm
            self.conn.execute("UPDATE toc_nodes SET centroid = ? WHERE node_id = ?",
                              (struct.pack(f"{len(mean)}f", *mean), node_id))
            written += 1

        for node_id, blob in rows:
            if node_id != current:
                if current is not None:
                    flush(current, acc)
                current, acc = node_id, []
            acc.append(np.frombuffer(blob, dtype=np.float32))
        if current is not None:
            flush(current, acc)

        # Roll section centroids up to documents so routing can stop early.
        for node_id, in self.conn.execute(
                "SELECT node_id FROM toc_nodes WHERE level = 1").fetchall():
            child = [np.frombuffer(b, dtype=np.float32) for b, in self.conn.execute(
                "SELECT centroid FROM toc_nodes WHERE parent_id = ? "
                "AND centroid IS NOT NULL", (node_id,))]
            if child:
                flush(node_id, child)
        if log:
            log(f"  toc: {written} centroids")
        return written

    # --- query ------------------------------------------------------------

    def nodes(self, level: int = 2) -> list[dict]:
        cur = self.conn.execute(
            "SELECT node_id, parent_id, level, label, doc_id, heading_path, "
            "chunk_lo, chunk_hi, n_chunks, n_tables, terms_json "
            "FROM toc_nodes WHERE level = ? ORDER BY node_id", (level,))
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]

    def _cached_nodes(self) -> list[dict]:
        if self._nodes is None:
            self._nodes = self.nodes(2)
            for node in self._nodes:
                node["terms"] = json.loads(node["terms_json"] or "{}")
        return self._nodes

    def _centroid_matrix(self):
        """All section centroids as one matrix, loaded once.

        Scoring regions one SQL query at a time cost 143 ms per route at
        20,000 sections, which is more than the search it was meant to
        prioritize. One read plus one matrix multiply instead.
        """
        if self._centroids is None:
            import numpy as np

            ids: list[int] = []
            vectors: list = []
            for node_id, blob in self.conn.execute(
                    "SELECT node_id, centroid FROM toc_nodes "
                    "WHERE level = 2 AND centroid IS NOT NULL ORDER BY node_id"):
                ids.append(node_id)
                vectors.append(np.frombuffer(blob, dtype=np.float32))
            if vectors:
                self._centroids = (np.asarray(ids, dtype=np.int64), np.stack(vectors))
            else:
                self._centroids = (np.zeros(0, dtype=np.int64), None)
        return self._centroids

    def outline(self, doc_id: str | None = None, max_rows: int = 50) -> list[dict]:
        """Compact human/model-readable outline — the manifest replacement."""
        if doc_id:
            rows = self.conn.execute(
                "SELECT label, heading_path, n_chunks FROM toc_nodes "
                "WHERE doc_id = ? AND level = 2 ORDER BY chunk_lo", (doc_id,))
            return [{"section": r[0], "heading_path": r[1], "n_chunks": r[2]}
                    for r in rows]
        rows = self.conn.execute(
            "SELECT label, doc_id, n_chunks, n_tables FROM toc_nodes "
            "WHERE level = 1 ORDER BY n_chunks DESC LIMIT ?", (max_rows,))
        return [{"document": r[0], "doc_id": r[1], "n_chunks": r[2], "n_tables": r[3]}
                for r in rows]

    # --- routing ----------------------------------------------------------

    def route(self, query: str, k: int = 5, *, level: int = 2) -> list[dict]:
        """Rank regions by how likely they are to contain the answer.

        Lexical signature overlap, plus embedding-centroid similarity when a
        query embedder is available. Returns *ranked*, not filtered: callers
        may prefer the top regions but every region stays addressable.
        """
        scored = self._score_regions(query, level=level)
        return [r.to_dict() for r in scored[:k]]

    def _score_regions(self, query: str, *, level: int = 2) -> list[Region]:
        terms = set(_terms(query))
        nodes = self._cached_nodes() if level == 2 else self.nodes(level)
        query_vec = self._embed_query(query)

        similarity_of: dict[int, float] = {}
        if query_vec is not None and level == 2:
            ids, matrix = self._centroid_matrix()
            if matrix is not None and matrix.shape[1] == query_vec.shape[0]:
                similarity_of = dict(zip(ids.tolist(),
                                         (matrix @ query_vec).tolist(), strict=True))

        regions: list[Region] = []
        for node in nodes:
            signature = node.get("terms") or json.loads(node.get("terms_json") or "{}")
            lexical = sum(weight for term, weight in signature.items() if term in terms)
            heading = (node.get("heading_path") or node.get("label") or "").lower()
            heading_hits = sum(1 for term in terms if term in heading)
            reasons = {}
            score = 0.0
            if lexical:
                score += 4.0 * lexical
                reasons["lexical"] = round(lexical, 5)
            if heading_hits:
                score += 0.5 * heading_hits
                reasons["heading_terms"] = heading_hits
            similarity = similarity_of.get(node["node_id"])
            if similarity is not None:
                score += similarity
                reasons["centroid_cosine"] = round(similarity, 4)
            regions.append(Region(
                node_id=node["node_id"], label=node["label"], doc_id=node["doc_id"],
                heading_path=node.get("heading_path"), level=node["level"],
                n_chunks=node["n_chunks"], score=score, reasons=reasons))
        regions.sort(key=lambda r: (-r.score, r.node_id))
        return regions

    def _embed_query(self, query: str):
        if self.embed_fn is None:
            return None
        try:
            import numpy as np

            vec = np.asarray(self.embed_fn([query])[0], dtype=np.float32)
        except Exception:
            return None
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def _centroid_similarity(self, node_id: int, query_vec) -> float | None:
        import numpy as np

        row = self.conn.execute(
            "SELECT centroid FROM toc_nodes WHERE node_id = ?", (node_id,)).fetchone()
        if row is None or row[0] is None:
            return None
        centroid = np.frombuffer(row[0], dtype=np.float32)
        if centroid.shape != query_vec.shape:
            return None
        return float(np.dot(query_vec, centroid))

    # --- ladder integration ----------------------------------------------

    def node_for_chunks(self, chunk_ids: list[int]) -> dict[int, int]:
        if not chunk_ids:
            return {}
        out: dict[int, int] = {}
        for i in range(0, len(chunk_ids), 900):
            batch = chunk_ids[i : i + 900]
            marks = ",".join("?" * len(batch))
            out.update({cid: node for cid, node in self.conn.execute(
                f"SELECT chunk_id, node_id FROM toc_chunks "
                f"WHERE chunk_id IN ({marks})", batch)})
        return out

    def scope_hits(self, query: str, hits: list[dict], *, regions: int = 5
                   ) -> list[dict]:
        """Reorder hits so those in the top-ranked regions come first.

        Stable within a region, and every input hit is returned — the routing
        layer changes priority order, not what is reachable.
        """
        if not hits:
            return hits
        ranked = self._score_regions(query)
        priority = {r.node_id: i for i, r in enumerate(ranked[:regions])}
        if not priority:
            return hits
        chunk_ids = [h["provenance"]["chunk_id"] for h in hits
                     if h.get("provenance", {}).get("chunk_id") is not None]
        node_of = self.node_for_chunks(chunk_ids)
        fallback = len(priority)

        def key(item):
            index, hit = item
            chunk_id = (hit.get("provenance") or {}).get("chunk_id")
            node = node_of.get(chunk_id)
            return (priority.get(node, fallback), index)

        return [hit for _, hit in sorted(enumerate(hits), key=key)]

    # --- reporting --------------------------------------------------------

    def stats(self) -> dict:
        row = self.conn.execute(
            "SELECT count(*), sum(level = 1), sum(level = 2), "
            "       sum(centroid IS NOT NULL) FROM toc_nodes").fetchone()
        sizes = [r[0] for r in self.conn.execute(
            "SELECT n_chunks FROM toc_nodes WHERE level = 2")]
        return {
            "nodes": row[0], "documents": row[1], "sections": row[2],
            "centroids": row[3],
            "mean_section_chunks": round(sum(sizes) / len(sizes), 2) if sizes else 0,
            "max_section_chunks": max(sizes) if sizes else 0,
            "selectivity_at_5": round(
                sum(sorted(sizes, reverse=True)[:5]) / sum(sizes), 4) if sizes else None,
        }

    def __repr__(self) -> str:
        if not self.ready():
            return "<Toc: not built (rnsr upgrade --toc)>"
        stats = self.stats()
        return (f"<Toc: {stats['documents']} documents, {stats['sections']} sections, "
                f"{stats['centroids']} centroids>")


def entropy(weights: list[float]) -> float:
    """Shannon entropy of a score distribution — how decisive a routing was."""
    total = sum(weights)
    if total <= 0:
        return 0.0
    out = 0.0
    for w in weights:
        p = w / total
        if p > 0:
            out -= p * math.log(p, 2)
    return out
