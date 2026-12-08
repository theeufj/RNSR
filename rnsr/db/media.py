"""Content-addressed media retention and the provenance chain.

Scanned pages are rendered to PNG and transcribed by a vision model at
ingest (rnsr/ingest/llm_hooks.py). Before this module the image was
discarded once the transcription was folded in, which quietly broke the
no-eviction rule the whole design rests on: if the model misread a figure,
the evidence was gone and no later query could check it.

Here the bytes are kept, addressed by sha256 so identical renders are
stored once, and every derived artifact records what it was derived *from*:

    media                  the bytes (or an external reference to them)
    media_provenance       media_sha -> (doc_id, page, bbox, role, detail)

That supports two things the system could not do before: an agent can pull
the retained page image back through a vision model when a transcript looks
wrong, and a user can be pointed at the exact page of the exact source file
an answer came from.

Source documents are registered by reference (path + sha256) by default and
can be inlined when a fully self-contained artifact is wanted. The sha256
pin is what detects a referenced source changing after ingest.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

MEDIA_DDL = """
CREATE TABLE IF NOT EXISTS media (
    media_sha  TEXT PRIMARY KEY,       -- sha256 of the bytes
    kind       TEXT NOT NULL,          -- page_image | source_document | table_crop
    mime       TEXT NOT NULL,
    n_bytes    INTEGER NOT NULL,
    bytes      BLOB,                   -- NULL when retained by reference only
    ref_path   TEXT,                   -- original location, always recorded
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_provenance (
    id        INTEGER PRIMARY KEY,
    media_sha TEXT NOT NULL REFERENCES media(media_sha),
    doc_id    TEXT,
    page      INTEGER,
    bbox      TEXT,                    -- JSON [x0,y0,x1,y1]; NULL = whole page
    role      TEXT NOT NULL,           -- transcription_source | source_document | …
    detail    TEXT                     -- JSON: model, extractor, confidence …
);

CREATE INDEX IF NOT EXISTS media_prov_doc  ON media_provenance(doc_id, page);
CREATE INDEX IF NOT EXISTS media_prov_sha  ON media_provenance(media_sha);
CREATE INDEX IF NOT EXISTS media_kind      ON media(kind);
"""

PAGE_IMAGE = "page_image"
SOURCE_DOCUMENT = "source_document"


def create_media_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(MEDIA_DDL)


def has_media(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='media'").fetchone())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def put_bytes(conn: sqlite3.Connection, data: bytes, *, kind: str, mime: str,
              ref_path: str | None = None) -> str:
    """Store bytes content-addressed; returns the sha256. Idempotent."""
    create_media_tables(conn)
    sha = sha256_bytes(data)
    conn.execute(
        "INSERT INTO media (media_sha, kind, mime, n_bytes, bytes, ref_path, created_at) "
        "VALUES (?,?,?,?,?,?,?) ON CONFLICT(media_sha) DO NOTHING",
        (sha, kind, mime, len(data), data, ref_path, datetime.now(UTC).isoformat()))
    return sha


def put_reference(conn: sqlite3.Connection, path: str | Path, *, kind: str,
                  mime: str = "application/octet-stream",
                  sha: str | None = None, inline: bool = False) -> str:
    """Register a file by reference (path + sha256), optionally inlining it.

    Referencing keeps the artifact small; inlining makes it self-contained.
    Either way the sha256 is recorded, which is what lets a later read detect
    that the source file has changed.
    """
    path = Path(path)
    if inline and path.exists():
        return put_bytes(conn, path.read_bytes(), kind=kind, mime=mime,
                         ref_path=str(path))
    create_media_tables(conn)
    sha = sha or (sha256_file(path) if path.exists() else f"missing:{path}")
    n_bytes = path.stat().st_size if path.exists() else 0
    conn.execute(
        "INSERT INTO media (media_sha, kind, mime, n_bytes, bytes, ref_path, created_at) "
        "VALUES (?,?,?,?,NULL,?,?) ON CONFLICT(media_sha) DO NOTHING",
        (sha, kind, mime, n_bytes, str(path), datetime.now(UTC).isoformat()))
    return sha


def link(conn: sqlite3.Connection, media_sha: str, *, role: str,
         doc_id: str | None = None, page: int | None = None,
         bbox: list | tuple | None = None, detail: dict | None = None) -> None:
    """Record what a stored object is provenance *for*."""
    create_media_tables(conn)
    exists = conn.execute(
        "SELECT 1 FROM media_provenance WHERE media_sha=? AND ifnull(doc_id,'')=? "
        "AND ifnull(page,-1)=? AND role=?",
        (media_sha, doc_id or "", -1 if page is None else page, role)).fetchone()
    if exists:
        return
    conn.execute(
        "INSERT INTO media_provenance (media_sha, doc_id, page, bbox, role, detail) "
        "VALUES (?,?,?,?,?,?)",
        (media_sha, doc_id, page, json.dumps(list(bbox)) if bbox else None, role,
         json.dumps(detail, default=str) if detail else None))


def get_bytes(conn: sqlite3.Connection, media_sha: str) -> bytes | None:
    """Retrieve stored bytes, reading from the external reference if needed.

    A reference whose content no longer matches the recorded sha256 is a
    changed source, which must be visible rather than silently returned.
    """
    if not has_media(conn):
        return None
    row = conn.execute(
        "SELECT bytes, ref_path FROM media WHERE media_sha = ?", (media_sha,)).fetchone()
    if row is None:
        return None
    data, ref_path = row[0], row[1]
    if data is not None:
        return bytes(data)
    if not ref_path:
        return None
    path = Path(ref_path)
    if not path.exists():
        raise FileNotFoundError(
            f"source retained by reference is missing: {ref_path} (sha {media_sha[:12]})")
    payload = path.read_bytes()
    actual = sha256_bytes(payload)
    if actual != media_sha and not media_sha.startswith("missing:"):
        raise ValueError(
            f"source has changed since ingest: {ref_path} "
            f"(recorded {media_sha[:12]}, now {actual[:12]})")
    return payload


def page_image(conn: sqlite3.Connection, doc_id: str, page: int) -> bytes | None:
    """The retained render of one page, if it was kept."""
    if not has_media(conn):
        return None
    row = conn.execute(
        "SELECT p.media_sha FROM media_provenance p JOIN media m "
        "  ON m.media_sha = p.media_sha "
        "WHERE p.doc_id = ? AND p.page = ? AND m.kind = ? "
        "ORDER BY p.id LIMIT 1", (doc_id, page, PAGE_IMAGE)).fetchone()
    return None if row is None else get_bytes(conn, row[0])


def media_for_doc(conn: sqlite3.Connection, doc_id: str) -> list[dict]:
    if not has_media(conn):
        return []
    cur = conn.execute(
        "SELECT m.media_sha, m.kind, m.mime, m.n_bytes, m.ref_path, "
        "       p.page, p.bbox, p.role, p.detail "
        "FROM media_provenance p JOIN media m ON m.media_sha = p.media_sha "
        "WHERE p.doc_id = ? ORDER BY p.page, p.id", (doc_id,))
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def stats(conn: sqlite3.Connection) -> dict:
    if not has_media(conn):
        return {"media": 0}
    rows = conn.execute(
        "SELECT kind, count(*), coalesce(sum(n_bytes),0), "
        "       sum(CASE WHEN bytes IS NULL THEN 1 ELSE 0 END) "
        "FROM media GROUP BY kind").fetchall()
    return {"media": {kind: {"n": n, "bytes": total, "by_reference": refs}
                      for kind, n, total, refs in rows}}


# --- the provenance chain -------------------------------------------------

def provenance(conn: sqlite3.Connection, *, doc_id: str | None = None,
               page: int | None = None, chunk_id: int | None = None,
               table: str | None = None, rowid: int | None = None,
               char_start: int | None = None, char_end: int | None = None) -> dict:
    """Resolve any derived artifact back to its source document and location.

    Accepts whatever identifiers a hit happens to carry — a chunk id, a
    table row, a character span — and returns the source document, its
    recorded path and sha256, the page, and any retained media for that page.
    This is the call a user makes to answer "where did this come from, and
    can I see it?".
    """
    out: dict = {"query": {k: v for k, v in {
        "doc_id": doc_id, "page": page, "chunk_id": chunk_id, "table": table,
        "rowid": rowid, "char_start": char_start, "char_end": char_end,
    }.items() if v is not None}}

    if chunk_id is not None:
        row = conn.execute(
            "SELECT doc_id, page, char_start, char_end, heading_path "
            "FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if row:
            doc_id = doc_id or row[0]
            page = page if page is not None else row[1]
            out["chunk"] = {"doc_id": row[0], "page": row[1], "char_start": row[2],
                            "char_end": row[3], "heading_path": row[4]}
            char_start = char_start if char_start is not None else row[2]
            char_end = char_end if char_end is not None else row[3]

    if table is not None:
        meta = conn.execute(
            "SELECT doc_id, title, page_start, page_end, status, extractor "
            "FROM manifest_tables WHERE table_name = ?", (table,)).fetchone()
        if meta:
            doc_id = doc_id or meta[0]
            out["table"] = {"table_name": table, "doc_id": meta[0], "title": meta[1],
                            "page_start": meta[2], "page_end": meta[3],
                            "status": meta[4], "extractor": meta[5]}
        if rowid is not None:
            try:
                cur = conn.execute(
                    f'SELECT rowid, * FROM "{table}" WHERE rowid = ?', (rowid,))
                row = cur.fetchone()
            except sqlite3.Error:
                row = None
            if row is not None:
                record = dict(zip([d[0] for d in cur.description], row, strict=True))
                out["row"] = record
                if page is None:
                    page = record.get("_page")
                bbox = record.get("_bbox")
                if bbox:
                    out["bbox"] = bbox

    if doc_id is not None:
        row = conn.execute(
            "SELECT doc_id, source_path, sha256, n_pages, parser, ingested_at "
            "FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row:
            out["source"] = {
                "doc_id": row[0], "source_path": row[1], "sha256": row[2],
                "n_pages": row[3], "parser": row[4], "ingested_at": row[5],
                "exists_on_disk": Path(row[1]).exists() if row[1] else False,
            }
        if char_start is not None and char_end is not None:
            span = conn.execute(
                "SELECT page FROM doc_text WHERE doc_id = ? AND char_start <= ? "
                "AND char_end > ? LIMIT 1", (doc_id, char_start, char_start)).fetchone()
            if span and page is None:
                page = span[0]

    out["page"] = page
    if doc_id is not None and has_media(conn):
        media = [m for m in media_for_doc(conn, doc_id)
                 if page is None or m.get("page") == page]
        out["media"] = media
        out["page_image_available"] = any(m["kind"] == PAGE_IMAGE for m in media)
    else:
        out["media"] = []
        out["page_image_available"] = False
    return out
