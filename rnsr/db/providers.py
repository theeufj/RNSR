"""Pluggable index providers for rungs 2 and 4.

The search ladder asks for "lexical top-k" and "semantic top-k"; which
library answers is a deployment choice, not an architectural one. This
module defines the two seams and the implementations behind them:

    text    fts5        SQLite FTS5, in-artifact           (default)
            tantivy     Lucene-class BM25, sidecar index
    vector  sqlite_vec  int8 vec0 brute force, in-artifact (default)
            usearch     HNSW over int8, sidecar file

Both non-default providers keep their index in a **sidecar directory** next
to the artifact (``corpus.db.idx/``) rather than inside it, because neither
library stores its index in SQLite. That trades the single-file property for
scale, so `pack`/`unpack` bundle the artifact and its sidecars into one
portable ``.rnsrpack`` zip when a single file is required.

Every provider is measured against the default before being adopted: see
docs/engine-poc-results.md. Defaults only change on evidence.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
from pathlib import Path
from typing import Protocol

import numpy as np

SIDECAR_SUFFIX = ".idx"
PACK_SUFFIX = ".rnsrpack"


# --- sidecar location -----------------------------------------------------

def db_path(conn: sqlite3.Connection) -> Path | None:
    """Filesystem path of the main database, or None for in-memory."""
    for _seq, name, file in conn.execute("PRAGMA database_list"):
        if name == "main":
            return Path(file) if file else None
    return None


def sidecar_dir(conn_or_path: sqlite3.Connection | str | Path, *,
                create: bool = False) -> Path | None:
    path = (db_path(conn_or_path) if isinstance(conn_or_path, sqlite3.Connection)
            else Path(conn_or_path))
    if path is None:
        return None
    side = path.with_name(path.name + SIDECAR_SUFFIX)
    if create:
        side.mkdir(parents=True, exist_ok=True)
    return side


# --- protocols ------------------------------------------------------------

class TextIndex(Protocol):
    name: str

    def ready(self, conn: sqlite3.Connection) -> bool: ...
    def build(self, conn: sqlite3.Connection, *, log=None) -> dict: ...
    def search(self, conn: sqlite3.Connection, query: str, k: int) -> list[dict]: ...


class VectorIndex(Protocol):
    name: str

    def ready(self, conn: sqlite3.Connection) -> bool: ...
    def ensure(self, conn: sqlite3.Connection, embed_fn, model: str) -> dict: ...
    def knn(self, conn: sqlite3.Connection, query_vec, k: int, *,
            exact: bool = False) -> list[tuple[int, float]]: ...


# --- text: FTS5 (default) -------------------------------------------------

class Fts5TextIndex:
    """SQLite FTS5 over chunks — the in-artifact default."""

    name = "fts5"

    def ready(self, conn: sqlite3.Connection) -> bool:
        return bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='fts_chunks'").fetchone())

    def build(self, conn: sqlite3.Connection, *, log=None) -> dict:
        from rnsr.db import fts

        n = fts.populate_fts(conn)
        conn.commit()
        return {"provider": self.name, "rows": n}

    def search(self, conn: sqlite3.Connection, query: str, k: int) -> list[dict]:
        from rnsr.db import fts

        terms = _tokens(query)
        return fts.match(conn, " OR ".join(terms) if terms else query, k)


# --- text: Tantivy --------------------------------------------------------

class TantivyTextIndex:
    """Lucene-class BM25 in a sidecar directory.

    Chunk text is not stored in the index (only `chunk_id` is), so the
    sidecar stays small and every hit resolves back through `chunks` — the
    retained text remains the single source of truth.
    """

    name = "tantivy"

    def __init__(self, heap_bytes: int = 256 * 1024 * 1024):
        self.heap_bytes = heap_bytes
        self._index = None
        self._path: Path | None = None

    # -- schema
    @staticmethod
    def _schema():
        import tantivy

        builder = tantivy.SchemaBuilder()
        # Signed, not unsigned: SQLite hands Python ints to tantivy as i64 and
        # a u64 column rejects them outright.
        builder.add_integer_field("chunk_id", stored=True, indexed=True, fast=True)
        builder.add_text_field("text", stored=False, tokenizer_name="en_stem")
        return builder.build()

    def index_path(self, conn: sqlite3.Connection) -> Path | None:
        side = sidecar_dir(conn)
        return None if side is None else side / "tantivy"

    def ready(self, conn: sqlite3.Connection) -> bool:
        path = self.index_path(conn)
        return bool(path and path.exists() and any(path.iterdir()))

    def _open(self, conn: sqlite3.Connection):
        import tantivy

        path = self.index_path(conn)
        if path is None:
            raise RuntimeError("tantivy needs an on-disk corpus (in-memory db given)")
        if self._index is None or self._path != path:
            self._index = tantivy.Index(self._schema(), path=str(path))
            self._path = path
        return self._index

    def build(self, conn: sqlite3.Connection, *, log=None, batch: int = 50_000) -> dict:
        path = self.index_path(conn)
        if path is None:
            raise RuntimeError("tantivy needs an on-disk corpus (in-memory db given)")
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        self._index = None

        import tantivy

        index = self._open(conn)
        writer = index.writer(heap_size=self.heap_bytes)
        n = 0
        cur = conn.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id")
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                break
            for chunk_id, text in rows:
                writer.add_document(tantivy.Document(chunk_id=chunk_id, text=text or ""))
                n += 1
            writer.commit()
            if log:
                log(f"  tantivy: {n} chunks")
        writer.commit()
        writer.wait_merging_threads()
        index.reload()
        (path / "rnsr_meta.json").write_text(json.dumps({"chunks": n}))
        return {"provider": self.name, "rows": n, "path": str(path)}

    def search(self, conn: sqlite3.Connection, query: str, k: int) -> list[dict]:
        index = self._open(conn)
        index.reload()
        searcher = index.searcher()
        terms = _tokens(query)
        text = " OR ".join(terms) if terms else query
        try:
            parsed = index.parse_query(text, ["text"])
        except ValueError:
            try:
                parsed = index.parse_query('"' + text.replace('"', "") + '"', ["text"])
            except ValueError:
                return []
        result = searcher.search(parsed, k)
        scored: list[tuple[int, float]] = []
        for score, address in result.hits:
            doc = searcher.doc(address)
            values = doc["chunk_id"]
            if values:
                # BM25 here is a similarity (higher is better) while FTS5's
                # bm25() is a distance (lower is better); negate so the hit
                # shape means the same thing to the ladder either way.
                scored.append((int(values[0]), -float(score)))
        return _hydrate_chunks(conn, scored)


# --- vector: sqlite-vec (default) -----------------------------------------

class SqliteVecVectorIndex:
    """int8 vec0 coarse pass + fp32 rescore, entirely inside the artifact."""

    name = "sqlite_vec"

    def __init__(self, rescore_pool: int = 4000):
        self.rescore_pool = rescore_pool

    def _store(self, conn: sqlite3.Connection):
        from rnsr.env.embeddings import EmbeddingStore

        return EmbeddingStore(conn, rescore_pool=self.rescore_pool)

    def ready(self, conn: sqlite3.Connection) -> bool:
        store = self._store(conn)
        return store.ready() and store.coarse_ready()

    def ensure(self, conn: sqlite3.Connection, embed_fn, model: str) -> dict:
        return {"provider": self.name, **self._store(conn).ensure(embed_fn, model)}

    def knn(self, conn: sqlite3.Connection, query_vec, k: int, *,
            exact: bool = False) -> list[tuple[int, float]]:
        return self._store(conn).knn(query_vec, k, exact=exact)


# --- vector: usearch ------------------------------------------------------

class UsearchVectorIndex:
    """HNSW over int8 vectors in a sidecar file, fp32 rescore from SQLite.

    Same two-stage shape as the sqlite-vec path — approximate coarse pass,
    exact rescore — but the coarse pass is a graph traversal instead of a
    full scan of every stored vector, which is what stops the pass growing
    with the corpus.
    """

    name = "usearch"

    def __init__(self, rescore_pool: int = 4000, *, connectivity: int | None = None,
                 expansion_add: int | None = None, expansion_search: int | None = None):
        self.rescore_pool = rescore_pool
        self.connectivity = connectivity
        self.expansion_add = expansion_add
        self.expansion_search = expansion_search
        self._index = None
        self._path: Path | None = None

    def index_path(self, conn: sqlite3.Connection) -> Path | None:
        side = sidecar_dir(conn)
        return None if side is None else side / "vectors.usearch"

    def ready(self, conn: sqlite3.Connection) -> bool:
        path = self.index_path(conn)
        from rnsr.env.embeddings import EmbeddingStore

        return bool(path and path.exists()) and EmbeddingStore(conn).ready()

    def _new_index(self, dim: int):
        from usearch.index import Index

        kwargs: dict = {"ndim": dim, "metric": "cos", "dtype": "i8"}
        for key, value in (("connectivity", self.connectivity),
                           ("expansion_add", self.expansion_add),
                           ("expansion_search", self.expansion_search)):
            if value is not None:
                kwargs[key] = value
        return Index(**kwargs)

    def _open(self, conn: sqlite3.Connection):
        path = self.index_path(conn)
        if path is None:
            raise RuntimeError("usearch needs an on-disk corpus (in-memory db given)")
        if self._index is None or self._path != path:
            from usearch.index import Index

            if not path.exists():
                raise RuntimeError(f"usearch index not built: {path}")
            self._index = Index.restore(str(path), view=True)
            self._path = path
        return self._index

    def ensure(self, conn: sqlite3.Connection, embed_fn, model: str) -> dict:
        from rnsr.env.embeddings import EmbeddingStore

        store = EmbeddingStore(conn, rescore_pool=self.rescore_pool)
        stats = store.ensure_fp32(embed_fn, model)
        stats.pop("vectors", None)
        path = self.index_path(conn)
        if path is None:
            raise RuntimeError("usearch needs an on-disk corpus (in-memory db given)")
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = conn.execute(
            "SELECT chunk_id, embedding FROM vec_chunks_fp32 ORDER BY chunk_id").fetchall()
        if not rows:
            return {"provider": self.name, **stats, "vectors_indexed": 0}
        dim = len(np.frombuffer(rows[0][1], dtype=np.float32))
        index = self._new_index(dim)
        keys = np.asarray([r[0] for r in rows], dtype=np.int64)
        # int8 storage mirrors the sqlite-vec tier so the two providers are
        # compared at the same precision, not at different ones.
        vectors = np.stack([
            np.clip(np.round(_unit(np.frombuffer(r[1], dtype=np.float32)) * 127.0),
                    -127, 127).astype(np.int8) for r in rows])
        index.add(keys, vectors)
        index.save(str(path))
        self._index = None                    # force a reopen against the new file
        return {"provider": self.name, **stats, "vectors_indexed": int(len(keys)),
                "path": str(path)}

    def knn(self, conn: sqlite3.Connection, query_vec, k: int, *,
            exact: bool = False) -> list[tuple[int, float]]:
        from rnsr.env.embeddings import EmbeddingStore

        store = EmbeddingStore(conn, rescore_pool=self.rescore_pool)
        q = _unit(np.asarray(query_vec, dtype=np.float32))
        if exact:
            return store.knn(q, k, exact=True)
        index = self._open(conn)
        quantized = np.clip(np.round(q * 127.0), -127, 127).astype(np.int8)
        # Same candidate budget as the sqlite-vec tier: the two providers are
        # only comparable if they rescore the same number of candidates. The
        # difference under test is how the candidates are found (graph walk vs
        # full scan), not how many there are.
        matches = index.search(quantized, max(self.rescore_pool, k))
        ids = [int(key) for key in matches.keys]
        if not ids:
            return []
        vecs = store._fp32(ids)
        scored = sorted(((cid, float(np.dot(q, _unit(v)))) for cid, v in vecs.items()),
                        key=lambda x: -x[1])
        return scored[:k]


# --- helpers --------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _tokens(query: str) -> list[str]:
    from rnsr.env.search import _terms

    return _terms(query)


def _hydrate_chunks(conn: sqlite3.Connection, scored: list[tuple[int, float]]
                    ) -> list[dict]:
    """Attach chunk metadata to (chunk_id, score) pairs, preserving rank.

    Returns the same field set as ``rnsr.db.fts.match`` so a provider swap is
    invisible to the ladder.
    """
    if not scored:
        return []
    ids = [cid for cid, _ in scored]
    marks = ",".join("?" * len(ids))
    cur = conn.execute(
        f"SELECT chunk_id, doc_id, page, char_start, char_end, heading_path, text "
        f"FROM chunks WHERE chunk_id IN ({marks})", ids)
    names = [d[0] for d in cur.description]
    by_id = {row[0]: dict(zip(names, row, strict=True)) for row in cur.fetchall()}
    out = []
    for cid, score in scored:
        row = by_id.get(cid)
        if row is not None:
            out.append({**row, "score": score})
    return out


# --- registry -------------------------------------------------------------

TEXT_INDEXES = {"fts5": Fts5TextIndex, "tantivy": TantivyTextIndex}
VECTOR_INDEXES = {"sqlite_vec": SqliteVecVectorIndex, "usearch": UsearchVectorIndex}


def get_text_index(name: str = "fts5", **kwargs) -> TextIndex:
    try:
        return TEXT_INDEXES[name](**kwargs)
    except KeyError:
        raise ValueError(
            f"unknown text index {name!r}; expected one of {sorted(TEXT_INDEXES)}") from None


def get_vector_index(name: str = "sqlite_vec", **kwargs) -> VectorIndex:
    try:
        return VECTOR_INDEXES[name](**kwargs)
    except KeyError:
        raise ValueError(
            f"unknown vector index {name!r}; expected one of {sorted(VECTOR_INDEXES)}"
        ) from None


# --- packing --------------------------------------------------------------

def pack(corpus: str | Path, out: str | Path | None = None) -> Path:
    """Bundle an artifact and its sidecar indexes into one portable file."""
    corpus = Path(corpus)
    out = Path(out) if out else corpus.with_suffix(corpus.suffix + PACK_SUFFIX)
    side = sidecar_dir(corpus)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(corpus, corpus.name)
        if side and side.exists():
            for path in sorted(side.rglob("*")):
                if path.is_file():
                    zf.write(path, str(Path(side.name) / path.relative_to(side)))
    return out


def unpack(pack_path: str | Path, dest_dir: str | Path | None = None) -> Path:
    """Inverse of `pack`; returns the restored corpus.db path."""
    pack_path = Path(pack_path)
    dest = Path(dest_dir) if dest_dir else pack_path.parent
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pack_path) as zf:
        zf.extractall(dest)
        names = zf.namelist()
    dbs = [n for n in names if n.endswith(".db") and "/" not in n]
    if not dbs:
        raise ValueError(f"{pack_path} contains no corpus .db at the top level")
    return dest / dbs[0]
