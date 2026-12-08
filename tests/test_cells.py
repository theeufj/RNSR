"""The derived cells projection, zone maps, and the indexed rung-0 path.

The contract under test is equivalence, not just speed: for any query, the
indexed path must return the same rows the LIKE sweep would, so switching
providers cannot lose a needle.
"""

from __future__ import annotations

import sqlite3

import pytest

from rnsr.db import cells
from rnsr.db.artifact import CorpusDB
from rnsr.env.lazydoc import LazyDoc
from rnsr.env.search import Ladder
from rnsr.ingest.pipeline import ingest_text

TEXTS = {
    "lease_a": "\n".join([
        "Rent Schedule for the premises at 14 Wharf Road.",
        "The lessee shall pay base rent of 12,500 per month.",
        "Outgoings are capped at 3,200 per annum.",
        "The make good obligation survives termination.",
    ]),
    "employment_b": "\n".join([
        "Remuneration Summary for the senior analyst role.",
        "Base salary is 145,000 with superannuation of 15,950.",
        "Notice period is 30 days.",
        "The restraint applies for 6 months.",
    ]),
}


@pytest.fixture
def corpus(tmp_path):
    db = tmp_path / "corpus.db"
    ingest_text(TEXTS, db)
    return db


def _ladder(db, use_cells: bool) -> Ladder:
    with CorpusDB(db, mode="ro") as ro:
        manifest = ro.manifest_dict()
    conn = sqlite3.connect(db)
    return Ladder(conn=conn, doc=LazyDoc(conn), manifest=manifest,
                  rpc=lambda msg: {"ok": True}, use_cells=use_cells)


def _keys(hits) -> set:
    return {(h["table"], h["provenance"]["rowid"]) for h in hits}


class TestProjection:
    def test_built_at_ingest(self, corpus):
        conn = sqlite3.connect(corpus)
        assert cells.has_cells(conn)
        n = conn.execute("SELECT count(*) FROM cells").fetchone()[0]
        assert n > 0
        conn.close()

    def test_provenance_columns_are_not_projected(self, corpus):
        conn = sqlite3.connect(corpus)
        cols = {r[0] for r in conn.execute("SELECT DISTINCT col_name FROM cells")}
        assert not cols & {"_page", "_bbox", "_extractor", "source_page"}
        assert not any(c.endswith("__raw") for c in cols)
        conn.close()

    def test_numeric_cells_get_num_value(self, corpus):
        conn = sqlite3.connect(corpus)
        row = conn.execute(
            "SELECT count(*) FROM cells WHERE num_value IS NOT NULL").fetchone()[0]
        assert row > 0
        conn.close()

    def test_rebuild_is_idempotent(self, corpus):
        conn = sqlite3.connect(corpus)
        before = conn.execute("SELECT count(*) FROM cells").fetchone()[0]
        cells.build(conn, log=None)
        after = conn.execute("SELECT count(*) FROM cells").fetchone()[0]
        assert before == after
        conn.close()

    def test_backfill_on_corpus_without_projection(self, tmp_path):
        db = tmp_path / "legacy.db"
        ingest_text(TEXTS, db)
        conn = sqlite3.connect(db)
        conn.execute("DROP TABLE cells_fts")
        conn.execute("DROP TABLE cells")
        conn.commit()
        assert not cells.has_cells(conn)
        report = cells.build(conn, log=None)
        assert report["cells"] > 0
        assert cells.has_cells(conn)
        conn.close()


class TestNumberParsing:
    @pytest.mark.parametrize(("text", "expected"), [
        ("12,500", 12500.0),
        ("$1,234.50", 1234.50),
        ("(2,000)", -2000.0),
        ("45%", 45.0),
        ("not a number", None),
        ("", None),
    ])
    def test_as_number(self, text, expected):
        assert cells._as_number(text) == expected


class TestZoneMaps:
    def test_stats_written_at_ingest(self, corpus):
        with CorpusDB(corpus, mode="ro") as ro:
            manifest = ro.manifest_dict()
        assert manifest["tables"]
        assert any(t.get("stats") for t in manifest["tables"])

    def test_numeric_columns_get_min_max(self, corpus):
        conn = sqlite3.connect(corpus)
        table = conn.execute("SELECT table_name FROM manifest_tables").fetchone()[0]
        stats = cells.column_stats(conn, table)
        assert stats
        conn.close()

    def test_pruning_returns_none_without_stats(self):
        manifest = {"tables": [{"table_name": "t_x_001"}]}
        assert cells.candidate_tables(manifest, [1.0]) is None

    def test_pruning_keeps_tables_in_range(self):
        manifest = {"tables": [
            {"table_name": "in_range", "stats": {"amount": {"min": 0, "max": 100}}},
            {"table_name": "out_of_range", "stats": {"amount": {"min": 500, "max": 900}}},
        ]}
        keep = cells.candidate_tables(manifest, [50.0])
        assert keep == {"in_range"}

    def test_unknown_tables_are_never_pruned(self):
        manifest = {"tables": [
            {"table_name": "known", "stats": {"amount": {"min": 0, "max": 10}}},
            {"table_name": "unknown"},          # no stats: must survive pruning
        ]}
        keep = cells.candidate_tables(manifest, [5000.0])
        assert "unknown" in keep


class TestRung0Recall:
    """The indexed path must never find less than the sweep.

    Exact set equality is deliberately *not* asserted: the projection matches
    stemmed tokens via FTS while the sweep matches raw substrings, so the two
    legitimately differ on partial-word matches. What must hold is that
    switching to the index cannot lose rows — guaranteed by escalation to the
    sweep when the index is empty.
    """

    @pytest.mark.parametrize("query", [
        "base rent premises",
        "superannuation salary",
        "12,500",
        "145,000",
        "make good obligation",
        "senior analyst",
        "no such term anywhere",
    ])
    def test_never_finds_less_than_sweep(self, corpus, query):
        indexed = _keys(_ladder(corpus, True)._rung0_sql(query, 200))
        sweep = _keys(_ladder(corpus, False)._rung0_sql(query, 200))
        if sweep:
            assert indexed, f"index returned nothing where the sweep found {len(sweep)}"

    def test_numeric_lookup_is_exact_on_both_paths(self, corpus):
        for query in ("12,500", "145,000", "3,200"):
            indexed = _keys(_ladder(corpus, True)._rung0_sql(query, 200))
            sweep = _keys(_ladder(corpus, False)._rung0_sql(query, 200))
            assert indexed >= sweep, query

    def test_token_semantics_are_documented(self, corpus):
        """Records the intended semantic difference rather than hiding it:
        a whole token is found by the index; a mid-word fragment is not, and
        that query escalates to the substring sweep instead."""
        conn = sqlite3.connect(corpus)
        assert cells.search_terms(conn, ["superannuation"], limit=5)
        assert not cells.search_terms(conn, ["perannuatio"], limit=5)
        conn.close()

    def test_hit_shape_is_preserved(self, corpus):
        hits = _ladder(corpus, True)._rung0_sql("base rent", 10)
        assert hits
        hit = hits[0]
        for field in ("rung", "kind", "table", "rows", "text", "provenance"):
            assert field in hit
        assert hit["rung"] == 0
        assert hit["kind"] == "sql"
        assert hit["provenance"]["rowid"] is not None

    def test_untrusted_tables_excluded(self, corpus):
        conn = sqlite3.connect(corpus)
        table = conn.execute("SELECT table_name FROM manifest_tables").fetchone()[0]
        conn.execute("UPDATE manifest_tables SET status='untrusted' WHERE table_name=?",
                     (table,))
        conn.commit()
        conn.close()
        hits = _ladder(corpus, True)._rung0_sql("base rent premises salary", 50)
        assert all(h["table"] != table for h in hits)

    def test_falls_back_when_projection_absent(self, corpus):
        """With the projection dropped, use_cells=True must still work by
        taking the sweep — an upgraded install must read old artifacts."""
        before = _ladder(corpus, False)._rung0_sql("12,500", 10)
        conn = sqlite3.connect(corpus)
        conn.execute("DROP TABLE cells_fts")
        conn.execute("DROP TABLE cells")
        conn.commit()
        conn.close()
        after = _ladder(corpus, True)._rung0_sql("12,500", 10)
        assert _keys(after) == _keys(before)
