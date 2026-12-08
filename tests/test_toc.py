"""TOC construction, routing, and the no-eviction guarantee.

The load-bearing test in this file is `TestNoEviction`: routing is allowed to
change the order hits come back in and nothing else. A routing layer that can
drop a region is a query-time eviction mechanism, which the design forbids.
"""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from rnsr.db.artifact import CorpusDB
from rnsr.env.lazydoc import LazyDoc
from rnsr.env.search import Ladder
from rnsr.env.toc import Toc
from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.pipeline import ingest

SECTIONS = {
    "Rent and Outgoings": ["The lessee pays base rent monthly.",
                           "Outgoings are capped annually."],
    "Make Good": ["The make good obligation survives termination.",
                  "Rectification works must be completed."],
    "Assignment": ["Assignment requires the lessor's consent.",
                   "Subletting follows the same process."],
}


def _parse(path):
    elements = []
    for i, (heading, paras) in enumerate(SECTIONS.items(), start=1):
        elements.append(Element("heading", heading, i, heading_level=1))
        for para in paras:
            elements.append(Element("text", para + " " + ("filler text. " * 20), i))
    elements.append(Element("text", "Marker token QQZX9911 appears exactly once.", 1))
    return ParsedDocument(doc_id="lease1", source_path=str(path), sha256="a" * 64,
                          n_pages=len(SECTIONS), parser="fake", elements=elements)


@pytest.fixture
def corpus(tmp_path):
    out = tmp_path / "corpus.db"
    ingest([tmp_path / "lease.pdf"], out, parse=_parse)
    return out


@pytest.fixture
def conn(corpus):
    c = sqlite3.connect(corpus)
    yield c
    c.close()


def _embed(dim=32, seed=3):
    def embed(texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash((seed, t))) % (2**32))
            v = rng.standard_normal(dim).astype(np.float32)
            out.append((v / np.linalg.norm(v)).tolist())
        return out
    return embed


class TestBuild:
    def test_not_ready_before_build(self, conn):
        assert not Toc(conn).ready()

    def test_build_creates_hierarchy(self, conn):
        toc = Toc(conn)
        report = toc.build()
        assert toc.ready()
        assert report["documents"] == 1
        assert report["sections"] >= len(SECTIONS)
        levels = {r[0] for r in conn.execute("SELECT DISTINCT level FROM toc_nodes")}
        assert {0, 1, 2} <= levels

    def test_sections_follow_heading_paths(self, conn):
        Toc(conn).build()
        labels = {r[0] for r in conn.execute(
            "SELECT label FROM toc_nodes WHERE level = 2")}
        assert any("Rent and Outgoings" in label for label in labels)

    def test_every_chunk_is_assigned(self, conn):
        Toc(conn).build()
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        mapped = conn.execute("SELECT count(*) FROM toc_chunks").fetchone()[0]
        assert mapped == total

    def test_rollup_counts_match(self, conn):
        Toc(conn).build()
        corpus_chunks = conn.execute(
            "SELECT n_chunks FROM toc_nodes WHERE level = 0").fetchone()[0]
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        assert corpus_chunks == total

    def test_rebuild_is_idempotent(self, conn):
        toc = Toc(conn)
        first = toc.build()
        second = Toc(conn).build()
        assert first["sections"] == second["sections"]
        assert first["nodes"] == second["nodes"]

    def test_centroids_built_when_vectors_exist(self, conn):
        from rnsr.env.embeddings import EmbeddingStore

        EmbeddingStore(conn).ensure(_embed(), "toy")
        report = Toc(conn).build()
        assert report["centroids"] > 0

    def test_build_without_vectors_is_fine(self, conn):
        assert Toc(conn).build()["centroids"] == 0

    def test_repr_before_and_after(self, conn):
        toc = Toc(conn)
        assert "not built" in repr(toc)
        toc.build()
        assert "sections" in repr(toc)


class TestRouting:
    def test_route_ranks_relevant_section_first(self, conn):
        toc = Toc(conn)
        toc.build()
        top = toc.route("make good rectification obligation", 3)
        assert top
        assert "Make Good" in top[0]["heading_path"]

    def test_route_explains_itself(self, conn):
        toc = Toc(conn)
        toc.build()
        why = toc.route("assignment subletting consent", 1)[0]["why"]
        assert why  # lexical / heading_terms / centroid_cosine

    def test_route_returns_all_when_k_large(self, conn):
        toc = Toc(conn)
        toc.build()
        n_sections = conn.execute(
            "SELECT count(*) FROM toc_nodes WHERE level = 2").fetchone()[0]
        assert len(toc.route("anything", 1000)) == n_sections

    def test_unmatched_query_still_returns_regions(self, conn):
        """Zero lexical overlap must not mean zero regions: the caller decides
        what to do with a weak routing, and every region stays addressable."""
        toc = Toc(conn)
        toc.build()
        assert toc.route("zzzz nonexistent vocabulary", 3)

    def test_outline_is_compact(self, conn):
        toc = Toc(conn)
        toc.build()
        assert toc.outline()
        assert toc.outline(doc_id="lease1")

    def test_signatures_are_capped_and_frequency_ranked(self, conn):
        """The mechanism behind the Stage 3 verdict.

        A signature keeps only the top-N most frequent terms of a region, so a
        token appearing once is dropped as soon as a region has more than N
        distinct terms — which is every real region. Routing is therefore
        structurally blind to needles, while lexical search finds them at once.
        On the 5,000-document benchmark corpus this was measured at 0 of 40
        planted tokens present in their own region's signature.
        """
        toc = Toc(conn)
        toc.build(top_terms=5)
        signatures = [json.loads(r[0]) for r in conn.execute(
            "SELECT terms_json FROM toc_nodes WHERE level = 2") if r[0]]
        assert signatures
        assert all(len(sig) <= 5 for sig in signatures)
        assert not any("qqzx9911" in sig for sig in signatures)

        from rnsr.db import fts

        assert fts.match(conn, "QQZX9911", 5)


class TestNoEviction:
    def _ladders(self, conn, corpus, toc):
        with CorpusDB(corpus, mode="ro") as ro:
            manifest = ro.manifest_dict()
        doc = LazyDoc(conn)
        flat = Ladder(conn=conn, doc=doc, manifest=manifest, rpc=lambda m: {"ok": True})
        routed = Ladder(conn=conn, doc=doc, manifest=manifest,
                        rpc=lambda m: {"ok": True}, toc=toc, route_regions=2)
        return flat, routed

    def test_routing_preserves_the_result_set(self, conn, corpus):
        toc = Toc(conn)
        toc.build()
        flat, routed = self._ladders(conn, corpus, toc)
        for query in ("make good", "assignment consent", "rent outgoings", "QQZX9911"):
            a = flat._run_rung(2, query, 10)
            b = routed._run_rung(2, query, 10)
            assert ({h["provenance"]["chunk_id"] for h in a}
                    == {h["provenance"]["chunk_id"] for h in b}), query

    def test_scope_hits_returns_every_hit(self, conn):
        toc = Toc(conn)
        toc.build()
        hits = [{"provenance": {"chunk_id": cid}} for cid, in
                conn.execute("SELECT chunk_id FROM chunks")]
        scoped = toc.scope_hits("make good", hits, regions=1)
        assert len(scoped) == len(hits)
        assert {id(h) for h in scoped} == {id(h) for h in hits}

    def test_scope_hits_promotes_the_routed_region(self, conn):
        toc = Toc(conn)
        toc.build()
        target = toc.route("make good rectification", 1)[0]
        node_chunks = {cid for cid, in conn.execute(
            "SELECT chunk_id FROM toc_chunks WHERE node_id = ?", (target["node_id"],))}
        hits = [{"provenance": {"chunk_id": cid}} for cid, in
                conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id DESC")]
        scoped = toc.scope_hits("make good rectification", hits, regions=1)
        assert scoped[0]["provenance"]["chunk_id"] in node_chunks

    def test_scope_hits_without_chunk_ids_is_safe(self, conn):
        toc = Toc(conn)
        toc.build()
        hits = [{"provenance": {"table": "t_x_001", "rowid": 1}}]
        assert toc.scope_hits("anything", hits, regions=2) == hits

    def test_broken_toc_does_not_break_search(self, conn, corpus):
        """A routing failure must degrade to unrouted search, not raise."""
        class Exploding:
            def scope_hits(self, *a, **kw):
                raise RuntimeError("routing exploded")

        with CorpusDB(corpus, mode="ro") as ro:
            manifest = ro.manifest_dict()
        ladder = Ladder(conn=conn, doc=LazyDoc(conn), manifest=manifest,
                        rpc=lambda m: {"ok": True}, toc=Exploding(), route_regions=3)
        assert ladder._run_rung(2, "make good", 5)


class TestStats:
    def test_stats_shape(self, conn):
        toc = Toc(conn)
        toc.build()
        stats = toc.stats()
        assert stats["documents"] == 1
        assert stats["sections"] >= 3
        assert stats["mean_section_chunks"] > 0

    def test_entropy_bounds(self):
        from rnsr.env.toc import entropy

        assert entropy([1.0, 0.0, 0.0]) == 0.0
        assert entropy([1.0, 1.0]) == pytest.approx(1.0)
        assert entropy([]) == 0.0
