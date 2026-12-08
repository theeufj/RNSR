"""LazyDoc: byte-budgeted caching, page streaming, and range reads.

The invariant across all of them is that the text the model sees is
byte-identical to the retained source regardless of access path — memory
policy must never change what is readable (spec section 1, commitment 4).
"""

from __future__ import annotations

import sqlite3

import pytest

from rnsr.env.lazydoc import LazyDoc
from rnsr.ingest.pipeline import ingest_text

SMALL = {f"doc_{i}": f"Document {i}. " + ("filler sentence about rent. " * 40)
         for i in range(6)}


@pytest.fixture
def conn(tmp_path):
    db = tmp_path / "corpus.db"
    ingest_text(SMALL, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


@pytest.fixture
def big_conn(tmp_path):
    """One document larger than the streaming threshold used in tests."""
    db = tmp_path / "big.db"
    ingest_text({"big": "\n".join(f"line {i} about outgoings and rent" for i in range(6000)),
                 "small": "a short document about superannuation"}, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


class TestMapping:
    def test_reads_full_text(self, conn):
        doc = LazyDoc(conn)
        assert doc["doc_0"].startswith("Document 0.")

    def test_missing_doc_raises_keyerror(self, conn):
        with pytest.raises(KeyError):
            LazyDoc(conn)["nope"]

    def test_len_and_iter(self, conn):
        doc = LazyDoc(conn)
        assert len(doc) == len(SMALL)
        assert set(doc) == set(SMALL)

    def test_repr_does_not_include_text(self, conn):
        assert "filler sentence" not in repr(LazyDoc(conn))


class TestCacheBudget:
    def test_byte_budget_bounds_residency(self, conn):
        doc = LazyDoc(conn, cache_bytes=2000)
        for doc_id in doc:
            doc[doc_id]
        assert doc.cache_stats()["bytes_resident"] <= 2000

    def test_oversized_document_is_not_cached(self, conn):
        doc = LazyDoc(conn, cache_bytes=10)
        text = doc["doc_0"]
        assert text                                  # still readable
        assert doc.cache_stats()["documents_resident"] == 0

    def test_count_cache_still_honoured(self, conn):
        doc = LazyDoc(conn, 2)
        for doc_id in doc:
            doc[doc_id]
        assert doc.cache_stats()["documents_resident"] <= 2

    def test_cache_hit_returns_same_text(self, conn):
        doc = LazyDoc(conn)
        assert doc["doc_1"] == doc["doc_1"]


class TestStreaming:
    def test_pages_cover_document_in_order(self, conn):
        doc = LazyDoc(conn)
        pages = list(doc.pages("doc_0"))
        assert [p[0] for p in pages] == sorted(p[0] for p in pages)
        assert "".join(p[2] for p in pages) == doc["doc_0"]

    def test_windows_cover_all_text(self, conn):
        doc = LazyDoc(conn)
        text = doc["doc_0"]
        joined = "".join(w for _, w in doc.windows("doc_0"))
        for probe in ("Document 0.", "filler sentence about rent."):
            assert probe in joined
        assert len(joined) >= len(text)

    def test_windows_offsets_are_absolute(self, big_conn):
        doc = LazyDoc(big_conn, stream_threshold=1024)
        full = doc["big"]
        for base, window in doc.windows("big"):
            assert full[base:base + len(window)] == window

    def test_small_documents_are_not_streamed(self, big_conn):
        doc = LazyDoc(big_conn, stream_threshold=10 * 1024 * 1024)
        assert len(list(doc.windows("small"))) == 1

    def test_large_documents_are_streamed(self, big_conn):
        doc = LazyDoc(big_conn, stream_threshold=1024)
        assert len(list(doc.windows("big"))) > 1

    def test_size_matches_text_length(self, conn):
        doc = LazyDoc(conn)
        assert doc.size("doc_0") == len(doc["doc_0"])


class TestTextRange:
    def test_range_matches_full_text_slice(self, big_conn):
        doc = LazyDoc(big_conn, stream_threshold=1024)
        full = doc["big"]
        for start, end in [(0, 50), (100, 400), (1500, 1600), (len(full) - 20, len(full))]:
            assert doc.text_range("big", start, end) == full[start:end]

    def test_range_spanning_pages(self, big_conn):
        doc = LazyDoc(big_conn, stream_threshold=1024)
        full = doc["big"]
        pages = list(doc.pages("big"))
        if len(pages) > 1:
            boundary = pages[1][1]
            assert doc.text_range("big", boundary - 30, boundary + 30) == \
                full[boundary - 30:boundary + 30]

    def test_empty_range(self, conn):
        assert LazyDoc(conn).text_range("doc_0", 10, 10) == ""

    def test_unicode_survives_range_read(self, tmp_path):
        db = tmp_path / "uni.db"
        text = "Sección uno — naïve café ☕ résumé\n" * 50
        ingest_text({"uni": text}, db)
        c = sqlite3.connect(db)
        try:
            doc = LazyDoc(c, cache_bytes=1)      # force the uncached path
            full = c.execute(
                "SELECT group_concat(text, '') FROM (SELECT text FROM doc_text "
                "WHERE doc_id='uni' ORDER BY page)").fetchone()[0]
            assert doc.text_range("uni", 0, 40) == full[0:40]
        finally:
            c.close()
