"""The derived `cells` projection: one indexed view over every t_* cell.

Rung 0 searches extracted tables by OR-ing ``lower(col) LIKE '%term%'``
across every candidate table (rnsr/env/search.py). A substring LIKE cannot
use a B-tree index, so the cost is a full scan of every table it touches —
measured at 377 ms p50 over 10,000 tables versus 10 ms over 300, i.e. it
grows with the table count rather than with the answer.

`cells` is a narrow, *derived* projection of the same data: one row per
(table, row, column) with the value in both text and numeric form. Two
indexed access paths replace the sweep:

* ``cells_fts`` — FTS5 over cell text, so term lookup is a single indexed
  query across the whole corpus instead of N table scans.
* ``cells.num_value`` — a real B-tree, so numeric equality is a seek.

Nothing is evicted and nothing moves: the ``t_*`` tables remain the typed,
agent-facing contract, and every cells row carries the ``table_name`` and
``row_id`` needed to fetch the authoritative row back. The projection is
rebuildable from the source tables at any time, which is what makes it safe
to treat as a cache rather than as data.
"""

from __future__ import annotations

import json
import sqlite3

from rnsr.db.schema import quote_ident

CELLS_DDL = """
CREATE TABLE IF NOT EXISTS cells (
    cell_id    INTEGER PRIMARY KEY,
    table_name TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    row_id     INTEGER NOT NULL,     -- rowid in the source t_* table
    col_name   TEXT NOT NULL,
    text_value TEXT,                 -- lowercased; NULL for numeric-only cells
    num_value  REAL,                 -- NULL when the cell is not numeric
    page       INTEGER
);
CREATE INDEX IF NOT EXISTS cells_num   ON cells(num_value) WHERE num_value IS NOT NULL;
CREATE INDEX IF NOT EXISTS cells_table ON cells(table_name, row_id);
CREATE INDEX IF NOT EXISTS cells_doc   ON cells(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS cells_fts USING fts5(
    text_value,
    content='cells',
    content_rowid='cell_id',
    tokenize='porter unicode61'
);
"""

# Columns that carry provenance rather than data; never projected as searchable
# cells (they are attached to each cell instead).
_SKIP_SUFFIX = "__raw"
_SKIP_COLS = frozenset({"_page", "_bbox", "_extractor", "source_page"})


def has_cells(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cells'").fetchone())


def create_cells(conn: sqlite3.Connection) -> None:
    conn.executescript(CELLS_DDL)


def _data_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [
        r[1] for r in conn.execute(f"PRAGMA table_info({quote_ident(table)})")
        if r[1] not in _SKIP_COLS and not r[1].endswith(_SKIP_SUFFIX)
    ]


def index_table(conn: sqlite3.Connection, table: str, doc_id: str) -> int:
    """Project one t_* table into cells. Returns the number of cells written."""
    cols = _data_columns(conn, table)
    if not cols:
        return 0
    select = ", ".join(quote_ident(c) for c in cols)
    has_page = any(
        r[1] == "_page" for r in conn.execute(f"PRAGMA table_info({quote_ident(table)})"))
    page_expr = '"_page"' if has_page else "NULL"
    rows = conn.execute(
        f"SELECT rowid, {page_expr}, {select} FROM {quote_ident(table)}").fetchall()

    payload: list[tuple] = []
    for row in rows:
        row_id, page = row[0], row[1]
        for col, value in zip(cols, row[2:], strict=True):
            if value is None:
                continue
            text_value: str | None
            num_value: float | None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                num_value = float(value)
                text_value = str(value).lower()
            else:
                text_value = str(value).lower()
                num_value = _as_number(text_value)
            payload.append((table, doc_id, row_id, col, text_value, num_value, page))
    if payload:
        conn.executemany(
            "INSERT INTO cells (table_name, doc_id, row_id, col_name, text_value, "
            "num_value, page) VALUES (?,?,?,?,?,?,?)", payload)
    return len(payload)


def _as_number(text: str) -> float | None:
    """Numeric reading of a text cell, tolerant of the usual document noise."""
    s = text.strip().replace(",", "").replace("$", "").replace("%", "")
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO cells_fts(cells_fts) VALUES ('delete-all')")
    conn.execute(
        "INSERT INTO cells_fts(rowid, text_value) "
        "SELECT cell_id, text_value FROM cells WHERE text_value IS NOT NULL")


def build(conn: sqlite3.Connection, *, tables: list[tuple[str, str]] | None = None,
          log=None) -> dict:
    """Build (or rebuild) the whole projection.

    `tables` is [(table_name, doc_id)]; discovered from manifest_tables when
    omitted, so this works as a backfill on any existing corpus.
    """
    create_cells(conn)
    conn.execute("DELETE FROM cells")
    if tables is None:
        tables = [
            (r[0], r[1]) for r in conn.execute(
                "SELECT table_name, doc_id FROM manifest_tables ORDER BY table_name")
        ]
    n_cells = 0
    for i, (table, doc_id) in enumerate(tables, start=1):
        try:
            n_cells += index_table(conn, table, doc_id)
        except sqlite3.Error:
            continue         # dropped/renamed table — projection stays best-effort
        if log and i % 2000 == 0:
            log(f"  cells: {i}/{len(tables)} tables · {n_cells} cells")
    rebuild_fts(conn)
    conn.commit()
    return {"tables": len(tables), "cells": n_cells}


# --- query helpers used by rung 0 -----------------------------------------

def _rows(conn: sqlite3.Connection, sql: str, params: tuple) -> list[dict]:
    """Run a query and return dicts regardless of the caller's row_factory
    (the sandbox's connection uses plain tuples; CorpusDB uses Row)."""
    try:
        cur = conn.execute(sql, params)
    except sqlite3.OperationalError:
        return []
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def search_terms(conn: sqlite3.Connection, terms: list[str], limit: int = 50
                 ) -> list[dict]:
    """Indexed term lookup across every extracted table."""
    match = " OR ".join(f'"{t}"' for t in terms if t)
    if not match:
        return []
    sql = (
        "SELECT c.table_name, c.doc_id, c.row_id, c.col_name, c.text_value, "
        "       c.num_value, c.page, bm25(cells_fts) AS score "
        "FROM cells_fts JOIN cells c ON c.cell_id = cells_fts.rowid "
        "WHERE cells_fts MATCH ? ORDER BY score LIMIT ?"
    )
    return _rows(conn, sql, (match, limit))


def search_numbers(conn: sqlite3.Connection, numbers: list[float], limit: int = 50
                   ) -> list[dict]:
    """Indexed numeric equality across every extracted table."""
    if not numbers:
        return []
    marks = ",".join("?" * len(numbers))
    sql = (
        f"SELECT table_name, doc_id, row_id, col_name, text_value, num_value, page, "
        f"       NULL AS score FROM cells WHERE num_value IN ({marks}) LIMIT ?"
    )
    return _rows(conn, sql, (*numbers, limit))


# --- zone maps -------------------------------------------------------------

def column_stats(conn: sqlite3.Connection, table: str) -> dict:
    """Per-column min/max/distinct-sample for one table (the zone map).

    Cheap to compute, and it is what lets a planner (or the model) skip a
    table that cannot possibly contain a value instead of scanning it.
    """
    stats: dict[str, dict] = {}
    for col in _data_columns(conn, table):
        q = quote_ident(col)
        try:
            row = conn.execute(
                f"SELECT min({q}), max({q}), count(DISTINCT {q}), count({q}) "
                f"FROM {quote_ident(table)}").fetchone()
        except sqlite3.Error:
            continue
        lo, hi, n_distinct, n_present = row
        entry: dict = {"n_present": n_present, "n_distinct": n_distinct}
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            entry["min"] = lo
            entry["max"] = hi
        else:
            entry["min_text"] = None if lo is None else str(lo)[:60]
            entry["max_text"] = None if hi is None else str(hi)[:60]
            if n_distinct and n_distinct <= 24:
                entry["values"] = [
                    (None if r[0] is None else str(r[0])[:60])
                    for r in conn.execute(
                        f"SELECT DISTINCT {q} FROM {quote_ident(table)} LIMIT 24")
                ]
        stats[col] = entry
    return stats


def write_table_stats(conn: sqlite3.Connection, table: str) -> dict:
    """Compute and store one table's zone map in manifest_tables.stats_json."""
    stats = column_stats(conn, table)
    ensure_stats_column(conn)
    conn.execute("UPDATE manifest_tables SET stats_json = ? WHERE table_name = ?",
                 (json.dumps(stats, default=str), table))
    return stats


def ensure_stats_column(conn: sqlite3.Connection) -> bool:
    """Add manifest_tables.stats_json if this corpus predates zone maps."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(manifest_tables)")}
    if "stats_json" in cols:
        return False
    conn.execute("ALTER TABLE manifest_tables ADD COLUMN stats_json TEXT")
    return True


def build_stats(conn: sqlite3.Connection, log=None) -> dict:
    """Backfill zone maps for every table in manifest_tables."""
    ensure_stats_column(conn)
    tables = [r[0] for r in conn.execute(
        "SELECT table_name FROM manifest_tables ORDER BY table_name")]
    written = 0
    for i, table in enumerate(tables, start=1):
        try:
            stats = column_stats(conn, table)
        except sqlite3.Error:
            continue
        conn.execute("UPDATE manifest_tables SET stats_json = ? WHERE table_name = ?",
                     (json.dumps(stats, default=str), table))
        written += 1
        if log and i % 2000 == 0:
            log(f"  stats: {i}/{len(tables)} tables")
    conn.commit()
    return {"tables": len(tables), "stats_written": written}


def candidate_tables(manifest: dict, numbers: list[float]) -> set[str] | None:
    """Tables whose zone maps could contain any of `numbers`.

    Returns None when pruning is impossible (no stats available), which the
    caller must read as "cannot prune" rather than "nothing matches" — the
    no-eviction rule applies to planning as much as to storage.
    """
    if not numbers:
        return None
    keep: set[str] = set()
    saw_stats = False
    for table in manifest.get("tables", []):
        stats = table.get("stats")
        if not stats:
            keep.add(table["table_name"])     # unknown: must not be pruned
            continue
        saw_stats = True
        for entry in stats.values():
            lo, hi = entry.get("min"), entry.get("max")
            if lo is None or hi is None:
                continue
            if any(lo <= n <= hi for n in numbers):
                keep.add(table["table_name"])
                break
    return keep if saw_stats else None
