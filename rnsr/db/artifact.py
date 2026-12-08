"""CorpusDB: typed wrapper around the corpus.db SQLite artifact."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from rnsr.db import schema

BUSY_TIMEOUT_MS = 30_000


def connect(path: str | Path, *, mode: str = "rw") -> sqlite3.Connection:
    """Open a corpus artifact with a lock wait configured.

    Every other entry point in the codebase used a bare ``sqlite3.connect``,
    so any concurrent access failed instantly instead of waiting.
    """
    if mode == "ro":
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(str(path))
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    return conn


class CorpusDB:
    """Open/create a corpus.db and provide manifest + text access.

    Query-time consumers open ``mode="rw"``: source data stays protected by
    the immutability triggers; only annotation columns and annotation_log
    are writable. ``mode="ro"`` maps to a SQLite read-only URI open.
    """

    def __init__(self, path: str | Path, mode: str = "ro"):
        self.path = Path(path)
        if mode not in ("ro", "rw"):
            raise ValueError(f"mode must be 'ro' or 'rw', got {mode!r}")
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        uri = f"file:{self.path}?mode={'ro' if mode == 'ro' else 'rw'}"
        self.conn = sqlite3.connect(uri, uri=True)
        self.conn.row_factory = sqlite3.Row
        # Wait rather than fail when another reader/writer holds the lock. A
        # long-running index build and a query session on the same artifact is
        # normal usage, and without this the loser raises "database is locked"
        # immediately (observed while building a TOC over a 1M-chunk corpus).
        self.conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")

    @classmethod
    def create(cls, path: str | Path) -> CorpusDB:
        """Create a fresh artifact with the core schema (fails if file exists)."""
        p = Path(path)
        if p.exists():
            raise FileExistsError(p)
        conn = sqlite3.connect(p)
        try:
            schema.create_corpus_db(conn)
        finally:
            conn.close()
        return cls(p, mode="rw")

    # --- manifest -----------------------------------------------------------

    def manifest_get(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM manifest WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def manifest_set(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO manifest (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )

    def manifest_dict(self) -> dict[str, Any]:
        """Full manifest as a plain dict, including per-table entries (§3.5)."""
        out = {
            row["key"]: json.loads(row["value"])
            for row in self.conn.execute("SELECT key, value FROM manifest")
        }
        cur = self.conn.execute("SELECT * FROM manifest_tables ORDER BY table_name")
        # stats_json (the zone map) postdates this schema, so corpora built
        # earlier simply do not have the column.
        has_stats = any(d[0] == "stats_json" for d in cur.description)
        tables = []
        for row in cur:
            entry = dict(row)
            raw_stats = entry.pop("stats_json", None) if has_stats else None
            entry["schema"] = json.loads(entry.pop("schema_json"))
            entry["checks"] = json.loads(entry.pop("checks_json"))
            entry["stats"] = json.loads(raw_stats) if raw_stats else None
            tables.append(entry)
        out["tables"] = tables
        return out

    # --- documents / text ---------------------------------------------------

    def doc_ids(self) -> list[str]:
        return [r["doc_id"] for r in self.conn.execute("SELECT doc_id FROM documents ORDER BY doc_id")]

    def full_text(self, doc_id: str) -> str:
        """Reassemble the full retained text of a document from doc_text pages."""
        rows = self.conn.execute(
            "SELECT text FROM doc_text WHERE doc_id = ? ORDER BY page", (doc_id,)
        ).fetchall()
        if not rows:
            raise KeyError(f"unknown doc_id: {doc_id}")
        return "".join(r["text"] for r in rows)

    def doc_dict(self) -> dict[str, str]:
        """The REPL-preloaded `doc` mapping: doc_id -> full text (§4)."""
        return {d: self.full_text(d) for d in self.doc_ids()}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> CorpusDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
