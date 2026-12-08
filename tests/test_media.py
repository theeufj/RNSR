"""Media retention and the provenance chain.

The guarantee under test: nothing a query can see is unattributable. Every
derived artifact resolves to a source document, a location in it, and — for
pages that were only ever read by a vision model — the retained image the
reading was derived from.
"""

from __future__ import annotations

import sqlite3

import pytest

from rnsr.config import Settings
from rnsr.db import media
from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.pipeline import ingest, ingest_text

PNG = (b"\x89PNG\r\n\x1a\n" + b"fake page render bytes" * 4)
PNG2 = (b"\x89PNG\r\n\x1a\n" + b"a different page" * 4)


@pytest.fixture
def conn(tmp_path):
    db = tmp_path / "corpus.db"
    ingest_text({"doc_a": "Rent is 12,500 per month.\nOutgoings are 3,200.",
                 "doc_b": "Salary is 145,000 per annum."}, db)
    c = sqlite3.connect(db)
    yield c
    c.close()


class TestContentAddressing:
    def test_put_returns_sha_and_roundtrips(self, conn):
        sha = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        assert sha == media.sha256_bytes(PNG)
        assert media.get_bytes(conn, sha) == PNG

    @staticmethod
    def _count(conn, kind: str) -> int:
        return conn.execute("SELECT count(*) FROM media WHERE kind=?", (kind,)).fetchone()[0]

    def test_identical_bytes_stored_once(self, conn):
        a = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        b = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        assert a == b
        assert self._count(conn, media.PAGE_IMAGE) == 1

    def test_different_bytes_stored_separately(self, conn):
        media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        media.put_bytes(conn, PNG2, kind=media.PAGE_IMAGE, mime="image/png")
        assert self._count(conn, media.PAGE_IMAGE) == 2

    def test_unknown_sha_returns_none(self, conn):
        media.create_media_tables(conn)
        assert media.get_bytes(conn, "0" * 64) is None

    def test_missing_media_table_is_not_an_error(self, tmp_path):
        db = tmp_path / "bare.db"
        ingest_text({"d": "text"}, db,
                    config=Settings(retain_page_images=False,
                                    retain_source_documents=False))
        c = sqlite3.connect(db)
        try:
            assert not media.has_media(c)
            assert media.get_bytes(c, "0" * 64) is None
            assert media.page_image(c, "d", 1) is None
        finally:
            c.close()


class TestReferences:
    def test_reference_reads_through_to_the_file(self, conn, tmp_path):
        src = tmp_path / "source.bin"
        src.write_bytes(PNG)
        sha = media.put_reference(conn, src, kind=media.SOURCE_DOCUMENT)
        assert sha == media.sha256_bytes(PNG)
        assert conn.execute("SELECT bytes FROM media WHERE media_sha=?",
                            (sha,)).fetchone()[0] is None
        assert media.get_bytes(conn, sha) == PNG

    def test_changed_source_is_detected(self, conn, tmp_path):
        src = tmp_path / "source.bin"
        src.write_bytes(PNG)
        sha = media.put_reference(conn, src, kind=media.SOURCE_DOCUMENT)
        src.write_bytes(PNG2)                      # edited after ingest
        with pytest.raises(ValueError, match="changed since ingest"):
            media.get_bytes(conn, sha)

    def test_deleted_source_is_reported(self, conn, tmp_path):
        src = tmp_path / "gone.bin"
        src.write_bytes(PNG)
        sha = media.put_reference(conn, src, kind=media.SOURCE_DOCUMENT)
        src.unlink()
        with pytest.raises(FileNotFoundError):
            media.get_bytes(conn, sha)

    def test_inline_keeps_bytes_in_the_artifact(self, conn, tmp_path):
        src = tmp_path / "source.bin"
        src.write_bytes(PNG)
        sha = media.put_reference(conn, src, kind=media.SOURCE_DOCUMENT, inline=True)
        src.unlink()
        assert media.get_bytes(conn, sha) == PNG   # survives the source going away


class TestPageImages:
    def test_page_image_lookup(self, conn):
        sha = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        media.link(conn, sha, role="transcription_source", doc_id="doc_a", page=3)
        assert media.page_image(conn, "doc_a", 3) == PNG
        assert media.page_image(conn, "doc_a", 4) is None

    def test_links_are_deduplicated(self, conn):
        sha = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        before = conn.execute("SELECT count(*) FROM media_provenance").fetchone()[0]
        for _ in range(3):
            media.link(conn, sha, role="transcription_source", doc_id="doc_a", page=1)
        after = conn.execute("SELECT count(*) FROM media_provenance").fetchone()[0]
        assert after - before == 1

    def test_stats_report_kinds(self, conn):
        media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        assert media.stats(conn)["media"][media.PAGE_IMAGE]["n"] == 1


class TestProvenanceChain:
    def test_chunk_resolves_to_source_document(self, conn):
        chunk_id = conn.execute("SELECT chunk_id FROM chunks LIMIT 1").fetchone()[0]
        out = media.provenance(conn, chunk_id=chunk_id)
        assert out["chunk"]["doc_id"]
        assert out["source"]["source_path"]
        assert out["source"]["sha256"]

    def test_table_row_resolves_to_source_document(self, conn):
        table = conn.execute("SELECT table_name FROM manifest_tables LIMIT 1").fetchone()[0]
        rowid = conn.execute(f'SELECT rowid FROM "{table}" LIMIT 1').fetchone()[0]
        out = media.provenance(conn, table=table, rowid=rowid)
        assert out["table"]["table_name"] == table
        assert out["row"]
        assert out["source"]["doc_id"] == out["table"]["doc_id"]

    def test_page_image_availability_is_reported(self, conn):
        chunk = conn.execute(
            "SELECT chunk_id, doc_id, page FROM chunks LIMIT 1").fetchone()
        assert media.provenance(conn, chunk_id=chunk[0])["page_image_available"] is False
        sha = media.put_bytes(conn, PNG, kind=media.PAGE_IMAGE, mime="image/png")
        media.link(conn, sha, role="transcription_source", doc_id=chunk[1], page=chunk[2])
        out = media.provenance(conn, chunk_id=chunk[0])
        assert out["page_image_available"] is True
        assert out["media"]

    def test_unknown_ids_do_not_raise(self, conn):
        out = media.provenance(conn, chunk_id=10**9, table="t_nope", rowid=5)
        assert out["media"] == []


class TestIngestRetention:
    def test_source_document_registered_by_reference(self, tmp_path):
        pdf = tmp_path / "fake.pdf"
        pdf.write_bytes(b"%PDF-1.4 not really a pdf")

        def parse(path):
            return ParsedDocument(
                doc_id="d1", source_path=str(path), sha256="a" * 64, n_pages=1,
                parser="fake", elements=[Element("text", "Revenue was 100.", 1)])

        out = tmp_path / "corpus.db"
        ingest([pdf], out, parse=parse)
        c = sqlite3.connect(out)
        try:
            row = c.execute(
                "SELECT kind, bytes, ref_path FROM media WHERE kind=?",
                (media.SOURCE_DOCUMENT,)).fetchone()
            assert row is not None
            assert row[1] is None                   # by reference, not inlined
            assert row[2] == str(pdf)
            assert media.provenance(c, doc_id="d1")["source"]["exists_on_disk"]
        finally:
            c.close()

    def test_inlining_is_opt_in(self, tmp_path):
        pdf = tmp_path / "fake2.pdf"
        pdf.write_bytes(b"%PDF-1.4 inline me")

        def parse(path):
            return ParsedDocument(
                doc_id="d2", source_path=str(path), sha256="b" * 64, n_pages=1,
                parser="fake", elements=[Element("text", "Costs were 50.", 1)])

        out = tmp_path / "inlined.db"
        ingest([pdf], out, parse=parse,
               config=Settings(retain_source_documents=True))
        c = sqlite3.connect(out)
        try:
            data = c.execute("SELECT bytes FROM media WHERE kind=?",
                             (media.SOURCE_DOCUMENT,)).fetchone()[0]
            assert bytes(data) == b"%PDF-1.4 inline me"
        finally:
            c.close()

    def test_retention_can_be_disabled(self, tmp_path):
        pdf = tmp_path / "fake3.pdf"
        pdf.write_bytes(b"%PDF-1.4 no retention")

        def parse(path):
            return ParsedDocument(
                doc_id="d3", source_path=str(path), sha256="c" * 64, n_pages=1,
                parser="fake", elements=[Element("text", "Nothing retained.", 1)])

        out = tmp_path / "none.db"
        ingest([pdf], out, parse=parse,
               config=Settings(retain_page_images=False,
                               retain_source_documents=False))
        c = sqlite3.connect(out)
        try:
            assert not media.has_media(c)
        finally:
            c.close()

    def test_scanned_page_images_are_retained(self, tmp_path, monkeypatch):
        """The gap this closes: a VLM-transcribed page used to leave no trace
        of what the model actually looked at."""
        pdf = tmp_path / "scanned.pdf"
        pdf.write_bytes(b"%PDF-1.4 scanned")

        def parse(path):
            return ParsedDocument(
                doc_id="s1", source_path=str(path), sha256="d" * 64, n_pages=2,
                parser="fake", elements=[Element("text", "page one text", 1)],
                scanned_pages=[2])

        import rnsr.ingest.llm_hooks as hooks

        monkeypatch.setattr(hooks, "rasterize_page", lambda p, page, **kw: PNG)

        def transcriber(path, pages):
            return {p: {"blocks": [{"kind": "text", "text": "transcribed body"}],
                        "tables": []} for p in pages}

        out = tmp_path / "scan.db"
        report = ingest([pdf], out, parse=parse, transcriber=transcriber)
        assert report.page_images_retained == 1
        c = sqlite3.connect(out)
        try:
            assert media.page_image(c, "s1", 2) == PNG
            prov = media.provenance(c, doc_id="s1", page=2)
            assert prov["page_image_available"] is True
            roles = {m["role"] for m in prov["media"]}
            assert "transcription_source" in roles
        finally:
            c.close()


class TestFastParseProvenance:
    def test_content_hash_is_a_real_sha256(self, tmp_path):
        """documents.sha256 must be a content hash: the fast path used to
        write a path+size+mtime identity into that column."""
        from rnsr.db.media import sha256_file
        from rnsr.ingest.fast_parse import stat_identity

        src = tmp_path / "doc.bin"
        src.write_bytes(b"some pdf-ish bytes")
        assert sha256_file(src) != stat_identity(src)

    def test_resume_key_is_independent_of_the_provenance_pin(self, tmp_path):
        """Bulk resume skips files by stat identity while documents.sha256
        holds a content hash. They were the same column once, so changing the
        hash silently made resume re-parse every file — hence stat_id."""
        from rnsr.db.schema import create_corpus_db

        db = tmp_path / "c.db"
        conn = sqlite3.connect(db)
        try:
            create_corpus_db(conn)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
            assert {"sha256", "stat_id"} <= cols
        finally:
            conn.close()

    def test_stat_identity_changes_on_touch_only(self, tmp_path):
        import os
        import time

        from rnsr.db.media import sha256_file
        from rnsr.ingest.fast_parse import stat_identity

        src = tmp_path / "doc.bin"
        src.write_bytes(b"unchanged content")
        before_stat, before_sha = stat_identity(src), sha256_file(src)
        time.sleep(0.01)
        os.utime(src, None)                        # touched, content identical
        assert stat_identity(src) != before_stat   # pin moves for no reason
        assert sha256_file(src) == before_sha      # content hash does not
