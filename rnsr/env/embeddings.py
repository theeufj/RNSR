"""Rung 4: lazy embeddings with a quantized cache (spec §5, Phase D).

Default tier: symmetric int8 quantization in a sqlite-vec ``vec0`` table
for the coarse KNN, with fp32 blobs kept alongside for exact rescoring of
the top candidates. Embeddings are computed on demand (first use pays once
per corpus) and written back into the same corpus.db — a compressed
*additional* view, never a replacement (§1.4).

The Quantizer interface is the seam for the PolarQuant upgrade path: it
slots in behind the same store if int8 fails the §8 recall bar at target
corpus scale.
"""

from __future__ import annotations

import json
import sqlite3
import struct
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Quantizer(Protocol):
    name: str

    def quantize(self, vecs: np.ndarray) -> list[bytes]: ...
    def coarse_topk(self, conn: sqlite3.Connection, query: np.ndarray,
                    pool: int) -> list[int]: ...


@dataclass
class Int8Quantizer:
    """Unit-normalize then scale to [-127, 127]; sqlite-vec native KNN."""

    name: str = "int8"

    def quantize(self, vecs: np.ndarray) -> list[bytes]:
        out = []
        for v in vecs:
            q = np.clip(np.round(_unit(v) * 127.0), -127, 127).astype(np.int8)
            out.append(q.tobytes())
        return out

    def coarse_topk(self, conn: sqlite3.Connection, query: np.ndarray,
                    pool: int) -> list[int]:
        q = np.clip(np.round(_unit(query) * 127.0), -127, 127).astype(np.int8)
        rows = conn.execute(
            "SELECT chunk_id FROM vec_chunks WHERE embedding MATCH vec_int8(?) "
            "AND k = ? ORDER BY distance",
            (q.tobytes(), pool),
        ).fetchall()
        return [r[0] for r in rows]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


class EmbeddingStore:
    """Lazy write-back embedding cache over the corpus chunks."""

    def __init__(self, conn: sqlite3.Connection, *,
                 quantizer: Quantizer | None = None,
                 rescore_pool: int = 4000):
        self.conn = conn
        self.quantizer = quantizer or Int8Quantizer()
        self.rescore_pool = rescore_pool
        self._load_vec_extension()

    def _load_vec_extension(self) -> None:
        import sqlite_vec

        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)

    def ready(self) -> bool:
        return bool(self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks_fp32'"
        ).fetchone())

    def ensure_fp32(self, embed_fn, model: str, *, batch: int = 64) -> dict:
        """Embed all chunks missing from the fp32 store and write them back.

        Split out from ``ensure`` so that every coarse index — sqlite-vec's
        int8 ``vec0`` table, a usearch file, anything later — is built over
        byte-identical vectors. Comparing two ANN providers is only meaningful
        if they index the same embeddings, and re-embedding a corpus costs
        real money.

        Returns the new vectors keyed by chunk_id alongside the usual stats,
        so a caller can populate its own index without a second read.
        """
        chunks = self.conn.execute(
            "SELECT chunk_id, text FROM chunks ORDER BY chunk_id"
        ).fetchall()
        have: set[int] = set()
        if self.ready():
            have = {r[0] for r in self.conn.execute(
                "SELECT chunk_id FROM vec_chunks_fp32")}
        todo = [(cid, text) for cid, text in chunks if cid not in have]
        if not todo:
            dim = self._stored_dim()
            return {"embedded": 0, "cached": len(have), "model": model, "dim": dim,
                    "vectors": {}}

        first = np.asarray(embed_fn([todo[0][1]])[0], dtype=np.float32)
        dim = int(first.shape[0])
        if not self.ready():
            self.conn.execute(
                "CREATE TABLE vec_chunks_fp32 ("
                "chunk_id INTEGER PRIMARY KEY, embedding BLOB NOT NULL)"
            )
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS embedding_meta "
                "(model TEXT, dim INTEGER, quantization TEXT)"
            )
            self.conn.execute("INSERT INTO embedding_meta VALUES (?,?,?)",
                              (model, dim, self.quantizer.name))
            self.conn.execute(
                "INSERT OR REPLACE INTO manifest VALUES ('rung4_meta', ?)",
                (json.dumps({"model": model, "dim": dim,
                             "quantization": self.quantizer.name}),),
            )

        vectors = [first]
        pending_ids = [todo[0][0]]
        for i in range(1, len(todo), batch):
            group = todo[i : i + batch]
            vecs = embed_fn([t for _, t in group])
            vectors += [np.asarray(v, dtype=np.float32) for v in vecs]
            pending_ids += [cid for cid, _ in group]
        arr = np.stack(vectors)
        self.conn.executemany(
            "INSERT INTO vec_chunks_fp32 VALUES (?, ?)",
            [(cid, struct.pack(f"{len(v)}f", *v))
             for cid, v in zip(pending_ids, arr, strict=True)])
        self.conn.commit()
        return {"embedded": len(pending_ids), "cached": len(have), "model": model,
                "dim": dim, "vectors": dict(zip(pending_ids, arr, strict=True))}

    def _stored_dim(self) -> int | None:
        row = self.conn.execute("SELECT dim FROM embedding_meta LIMIT 1").fetchone()
        return None if row is None else int(row[0])

    def coarse_ready(self) -> bool:
        return bool(self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'").fetchone())

    def ensure(self, embed_fn, model: str, *, batch: int = 64) -> dict:
        """Embed all chunks not yet cached; write int8 + fp32 back. embed_fn:
        list[str] -> list[list[float]] (sync; the child RPCs to the parent)."""
        stats = self.ensure_fp32(embed_fn, model, batch=batch)
        new_vectors: dict = stats.pop("vectors", {})
        dim = stats.get("dim")
        if not self.coarse_ready() and dim:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
                f"chunk_id INTEGER PRIMARY KEY, embedding int8[{dim}])"
            )
            # A fresh coarse index must cover everything already in fp32, not
            # just this call's additions (the fp32 store may predate it).
            new_vectors = self._all_fp32()
        if new_vectors:
            # vec0 virtual tables reject INSERT OR REPLACE (the conflict clause
            # is not honoured, the insert just fails on the primary key), so
            # already-indexed ids are filtered out rather than overwritten.
            existing = {r[0] for r in self.conn.execute(
                "SELECT chunk_id FROM vec_chunks")} if self.coarse_ready() else set()
            ids = [cid for cid in new_vectors if cid not in existing]
            if ids:
                arr = np.stack([new_vectors[cid] for cid in ids])
                blobs = self.quantizer.quantize(arr)
                self.conn.executemany(
                    "INSERT INTO vec_chunks VALUES (?, vec_int8(?))",
                    list(zip(ids, blobs, strict=True)))
                self.conn.commit()
        return stats

    def reset(self) -> None:
        """Drop the vector cache so it can be rebuilt from scratch.

        Loading the sqlite-vec extension first is required: without it the
        ``vec_chunks`` virtual table cannot even be dropped ("no such module:
        vec0"), which silently leaves a stale coarse index behind a fresh fp32
        store — two sets of vectors that no longer correspond.
        """
        for table in ("vec_chunks", "vec_chunks_fp32", "embedding_meta"):
            self.conn.execute(f"DROP TABLE IF EXISTS {table}")
        self.conn.execute("DELETE FROM manifest WHERE key = 'rung4_meta'")
        self.conn.commit()

    def _all_fp32(self) -> dict[int, np.ndarray]:
        return {cid: np.frombuffer(blob, dtype=np.float32) for cid, blob in
                self.conn.execute("SELECT chunk_id, embedding FROM vec_chunks_fp32")}

    # SQLITE_MAX_VARIABLE_NUMBER is 32766 on current builds and 999 on older
    # ones; stay well under both rather than depending on the build.
    _ID_BATCH = 900

    def _fp32(self, chunk_ids: list[int]) -> dict[int, np.ndarray]:
        """Fetch fp32 vectors by id, batched.

        A single ``IN (...)`` with one placeholder per id fails outright once
        the candidate list is large ("too many SQL variables"), which made
        rescoring unusable on million-chunk corpora.
        """
        out: dict[int, np.ndarray] = {}
        for i in range(0, len(chunk_ids), self._ID_BATCH):
            batch = chunk_ids[i : i + self._ID_BATCH]
            marks = ",".join("?" * len(batch))
            for cid, blob in self.conn.execute(
                f"SELECT chunk_id, embedding FROM vec_chunks_fp32 "
                f"WHERE chunk_id IN ({marks})", batch):
                out[cid] = np.frombuffer(blob, dtype=np.float32)
        return out

    def knn(self, query_vec, k: int = 10, *, exact: bool = False) -> list[tuple[int, float]]:
        """(chunk_id, cosine) top-k: quantized coarse pass + fp32 rescore.
        exact=True skips the coarse pass (ablation ground truth)."""
        q = _unit(np.asarray(query_vec, dtype=np.float32))
        if exact:
            return self._exact_knn(q, k)
        ids = self.quantizer.coarse_topk(self.conn, q, self.rescore_pool)
        vecs = self._fp32(ids)
        scored = sorted(
            ((cid, float(np.dot(q, _unit(v)))) for cid, v in vecs.items()),
            key=lambda x: -x[1],
        )
        return scored[:k]

    def _exact_knn(self, q: np.ndarray, k: int, *, batch: int = 4096
                   ) -> list[tuple[int, float]]:
        """Exhaustive fp32 search, streamed.

        Reads the store in batches and keeps only the running top-k. Loading
        every vector first would need ~1 GB of resident memory per million
        256-dimensional chunks, inside a memory-capped sandbox, to answer one
        query — and this is the ground truth an ablation compares against, so
        it has to survive the largest corpus, not just the smallest.
        """
        import heapq

        cur = self.conn.execute("SELECT chunk_id, embedding FROM vec_chunks_fp32")
        heap: list[tuple[float, int]] = []
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                break
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
            norms = np.linalg.norm(mat, axis=1)
            norms[norms == 0] = 1.0
            scores = (mat @ q) / norms
            for cid, score in zip(ids, scores, strict=True):
                if len(heap) < k:
                    heapq.heappush(heap, (float(score), int(cid)))
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, (float(score), int(cid)))
        return [(cid, score) for score, cid in sorted(heap, key=lambda x: -x[0])]
