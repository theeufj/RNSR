"""Multimodal page-image embedding index (ColPali-style visual page retrieval).

Renders PDF/image pages lazily at 100 DPI, embeds each page image into a unified
text+image vector space (e.g. ``gemini-embedding-2``), and caches normalized fp32
vectors in the parent-owned ``<corpus>.vec.db`` sidecar (never mutating the
frozen ``corpus.db``). Subsequent queries on the same corpus retrieve top-k
matching pages in milliseconds at zero embedding cost.
"""

from __future__ import annotations

import io
import sqlite3
import struct
import threading
from pathlib import Path

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _render_pdf_pages(source_path: Path, pages: list[int], *, dpi: int,
                      render_lock: threading.Lock | None) -> list[tuple[int, bytes]]:
    ext = source_path.suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"):
        from PIL import Image

        img = Image.open(source_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return [(1, buf.getvalue())]

    import pypdfium2 as pdfium

    out: list[tuple[int, bytes]] = []
    ctx = render_lock if render_lock is not None else threading.Lock()
    with ctx:
        pdf = pdfium.PdfDocument(str(source_path))
        try:
            n_pdf = len(pdf)
            for p in pages:
                if 1 <= p <= n_pdf:
                    pil = pdf[p - 1].render(scale=dpi / 72.0).to_pil()
                    buf = io.BytesIO()
                    pil.save(buf, format="PNG")
                    out.append((p, buf.getvalue()))
        finally:
            pdf.close()
    return out


class PageEmbeddingStore:
    """Lazy multimodal page-image embedding cache in ``<corpus>.vec.db``."""

    def __init__(self, corpus_conn: sqlite3.Connection, cache_conn: sqlite3.Connection):
        self.source = corpus_conn
        self.conn = cache_conn
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS page_embeddings ("
            "doc_id TEXT NOT NULL, "
            "page INTEGER NOT NULL, "
            "source_sha256 TEXT NOT NULL, "
            "model TEXT NOT NULL, "
            "dim INTEGER NOT NULL, "
            "embedding BLOB NOT NULL, "
            "PRIMARY KEY (doc_id, page))"
        )
        self.conn.commit()

    def ensure(
        self,
        embed_images_fn,
        model: str,
        *,
        doc_id: str | None = None,
        dpi: int = 100,
        batch: int = 16,
        render_lock: threading.Lock | None = None,
    ) -> dict:
        """Embed all missing/stale visual pages for ``doc_id`` (or the whole corpus)."""
        if doc_id is not None:
            docs = self.source.execute(
                "SELECT doc_id, source_path, sha256, n_pages FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchall()
        else:
            docs = self.source.execute(
                "SELECT doc_id, source_path, sha256, n_pages FROM documents ORDER BY doc_id"
            ).fetchall()

        embedded = 0
        cached = 0
        for did, source_path_str, sha, n_pages in docs:
            src = Path(source_path_str)
            if not src.exists():
                continue
            ext = src.suffix.lower()
            if ext not in (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"):
                continue
            total_pages = max(1, int(n_pages or 1))
            stored = {
                row[0]: (row[1], row[2])
                for row in self.conn.execute(
                    "SELECT page, source_sha256, model FROM page_embeddings WHERE doc_id = ?",
                    (did,),
                ).fetchall()
            }
            missing = [
                p for p in range(1, total_pages + 1)
                if stored.get(p) != (sha or "", model)
            ]
            cached += total_pages - len(missing)
            if not missing:
                continue
            rendered = _render_pdf_pages(src, missing, dpi=dpi, render_lock=render_lock)
            for i in range(0, len(rendered), batch):
                chunk = rendered[i : i + batch]
                vecs = embed_images_fn([png for _, png in chunk])
                for (p, _png), vec in zip(chunk, vecs, strict=True):
                    arr = _unit(np.asarray(vec, dtype=np.float32))
                    blob = struct.pack(f"{len(arr)}f", *arr)
                    self.conn.execute(
                        "INSERT OR REPLACE INTO page_embeddings "
                        "(doc_id, page, source_sha256, model, dim, embedding) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (did, p, sha or "", model, int(arr.shape[0]), blob),
                    )
                    embedded += 1
            self.conn.commit()
        return {"embedded": embedded, "cached": cached, "model": model}

    def search(
        self,
        query_vec,
        *,
        model: str,
        doc_id: str | None = None,
        k: int = 5,
    ) -> list[dict]:
        """Exact cosine top-k page hits across cached page-image vectors."""
        q = _unit(np.asarray(query_vec, dtype=np.float32))
        if doc_id is not None:
            rows = self.conn.execute(
                "SELECT doc_id, page, embedding FROM page_embeddings WHERE doc_id = ? AND model = ?",
                (doc_id, model),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT doc_id, page, embedding FROM page_embeddings WHERE model = ?",
                (model,),
            ).fetchall()
        scored = []
        for did, page, blob in rows:
            v = np.frombuffer(blob, dtype=np.float32)
            if v.shape != q.shape:
                continue
            scored.append({"doc_id": did, "page": int(page), "score": round(float(np.dot(q, _unit(v))), 4)})
        scored.sort(key=lambda x: -x["score"])
        return scored[:k]
