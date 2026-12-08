"""LazyDoc: the `doc` mapping backed by the corpus db.

At 80 documents an eager dict is fine; at 18,000 it is gigabytes inside a
memory-capped sandbox. LazyDoc keeps the same Mapping interface the tools
and the model rely on (doc[id], doc.items(), len(doc)) while bounding what
is resident.

Three properties matter at corpus scale:

* The cache is budgeted in **bytes, not documents**. A 32-document cache is
  unbounded in practice — 32 x a 40 MB filing is 1.3 GB. The budget is what
  actually caps RSS.
* ``pages()`` and ``windows()`` stream a document from ``doc_text`` without
  ever materializing it, so scanning (rung 1) is O(window) in memory rather
  than O(document).
* ``text_range()`` reads a byte range straight out of the stored page via
  SQLite incremental blob I/O, so resolving a provenance offset costs the
  span, not the page.
"""

from __future__ import annotations

import sqlite3
from collections import OrderedDict
from collections.abc import Iterator, Mapping

DEFAULT_CACHE_BYTES = 256 * 1024 * 1024

# Below this size a document is read whole: streaming costs one SQL round trip
# per page, which measurably dominates when pages are small, and a document
# this size cannot threaten the memory budget on its own.
DEFAULT_STREAM_THRESHOLD = 1024 * 1024


class LazyDoc(Mapping):
    def __init__(self, conn: sqlite3.Connection, cache_size: int | None = None, *,
                 cache_bytes: int = DEFAULT_CACHE_BYTES,
                 stream_threshold: int = DEFAULT_STREAM_THRESHOLD):
        """`cache_size` (document count) is accepted for backwards
        compatibility; `cache_bytes` is the budget that actually binds."""
        self._conn = conn
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_size = cache_size
        self._cache_bytes = max(cache_bytes, 1)
        self._stream_threshold = stream_threshold
        self._resident = 0
        self._sizes: dict[str, int] = {}
        self._ids: list[str] = [
            r[0] for r in conn.execute("SELECT doc_id FROM documents ORDER BY doc_id")
        ]

    # --- Mapping ------------------------------------------------------------

    def __getitem__(self, doc_id: str) -> str:
        if doc_id in self._cache:
            self._cache.move_to_end(doc_id)
            return self._cache[doc_id]
        rows = self._conn.execute(
            "SELECT text FROM doc_text WHERE doc_id = ? ORDER BY page", (doc_id,)
        ).fetchall()
        if not rows:
            raise KeyError(doc_id)
        text = "".join(r[0] for r in rows)
        self._admit(doc_id, text)
        return text

    def __iter__(self) -> Iterator[str]:
        return iter(self._ids)

    def __len__(self) -> int:
        return len(self._ids)

    def __repr__(self) -> str:  # keep the REPL from printing gigabytes
        return f"<LazyDoc: {len(self._ids)} documents (db-backed, lazy)>"

    def _admit(self, doc_id: str, text: str) -> None:
        size = len(text)
        if size > self._cache_bytes:
            return                      # never let one document evict everything
        self._cache[doc_id] = text
        self._resident += size
        if self._cache_size is not None:
            while len(self._cache) > self._cache_size:
                self._evict()
        while self._resident > self._cache_bytes and self._cache:
            self._evict()

    def _evict(self) -> None:
        _, evicted = self._cache.popitem(last=False)
        self._resident -= len(evicted)

    # --- streaming access ---------------------------------------------------

    def pages(self, doc_id: str) -> Iterator[tuple[int, int, str]]:
        """Yield (page, char_start, text) in order without caching the doc."""
        yield from self._conn.execute(
            "SELECT page, char_start, text FROM doc_text WHERE doc_id = ? ORDER BY page",
            (doc_id,))

    def size(self, doc_id: str) -> int:
        """Retained text length, from the stored offsets (no text read)."""
        if doc_id not in self._sizes:
            row = self._conn.execute(
                "SELECT max(char_end) FROM doc_text WHERE doc_id = ?", (doc_id,)).fetchone()
            if row is None or row[0] is None:
                raise KeyError(doc_id)
            self._sizes[doc_id] = int(row[0])
        return self._sizes[doc_id]

    def windows(self, doc_id: str, *, overlap: int = 512,
                window: int | None = None) -> Iterator[tuple[int, str]]:
        """Yield (absolute_char_start, text) windows covering the document.

        Consecutive windows share `overlap` characters so a match spanning a
        window boundary is still found; callers dedupe by absolute offset.

        Windows are cut on character offsets rather than on pages, because
        pagination is not a memory guarantee: ``ingest_text`` puts an entire
        document on page 1, so a page-granular stream would materialize it
        whole. Small documents are yielded in one piece — streaming only pays
        for itself once a document is large enough to matter to the budget.
        """
        total = self.size(doc_id)
        if total <= self._stream_threshold:
            yield 0, self[doc_id]
            return
        span = window or self._stream_threshold
        step = max(span - overlap, 1)
        start = 0
        while start < total:
            text = self.text_range(doc_id, start, min(start + span, total))
            if not text:
                break
            yield start, text
            if start + span >= total:
                break
            start += step

    def text_range(self, doc_id: str, char_start: int, char_end: int) -> str:
        """Read one span of retained text without materializing its page.

        Uses SQLite incremental blob I/O where available (the mmap-style
        path), falling back to a page read. Offsets are the canonical
        document offsets recorded at ingest.
        """
        if char_end <= char_start:
            return ""
        if doc_id in self._cache:
            return self._cache[doc_id][char_start:char_end]
        rows = self._conn.execute(
            "SELECT rowid, char_start, char_end, length(text), "
            "       length(cast(text AS BLOB)) FROM doc_text "
            "WHERE doc_id = ? AND char_end > ? AND char_start < ? ORDER BY page",
            (doc_id, char_start, char_end)).fetchall()
        if not rows:
            raise KeyError(doc_id)
        out: list[str] = []
        for rowid, p_start, p_end, n_chars, n_bytes in rows:
            lo = max(char_start, p_start) - p_start
            hi = min(char_end, p_end) - p_start
            out.append(self._slice_page(rowid, lo, hi, ascii_only=n_chars == n_bytes))
        return "".join(out)

    def _slice_page(self, rowid: int, lo: int, hi: int, *, ascii_only: bool) -> str:
        """Slice one stored page.

        Blob I/O addresses *bytes* while every offset in this system is a
        *character* offset. The two coincide only when the page is pure
        ASCII, so the incremental-blob path is taken only then; otherwise the
        page is read and sliced. Getting this wrong silently returns the
        wrong span, which would corrupt provenance rather than merely slow it.
        """
        if ascii_only:
            try:
                with self._conn.blobopen("doc_text", "text", rowid, readonly=True) as blob:
                    return blob[lo:hi].decode("ascii")
            except (AttributeError, sqlite3.Error, UnicodeDecodeError):
                pass
        row = self._conn.execute(
            "SELECT text FROM doc_text WHERE rowid = ?", (rowid,)).fetchone()
        return "" if row is None else row[0][lo:hi]

    # --- introspection ------------------------------------------------------

    def cache_stats(self) -> dict:
        return {
            "documents_resident": len(self._cache),
            "bytes_resident": self._resident,
            "budget_bytes": self._cache_bytes,
        }
