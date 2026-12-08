"""Pluggable rung-2/rung-4 index providers.

The contract is substitutability: whichever provider answers, the ladder
receives the same field set and resolves hits back to the same retained
text. Provider-specific ranking may differ; provenance may not.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from rnsr.db import providers
from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.pipeline import ingest

TOPIC_WORDS = ["revenue", "lease", "salary", "variation", "premium",
               "goodwill", "outgoings", "restraint", "retention", "excess"]


def _parse(path):
    elements = [
        Element("text", f"Clause {i} concerns {TOPIC_WORDS[i % 10]} obligations "
                        f"and the associated {TOPIC_WORDS[(i + 3) % 10]} amount. " * 8, 1)
        for i in range(60)
    ]
    elements.append(Element("text", "The unique marker token is QQZX9911 for audit.", 1))
    return ParsedDocument(doc_id="d1", source_path=str(path), sha256="a" * 64,
                          n_pages=1, parser="fake", elements=elements)


@pytest.fixture
def corpus(tmp_path):
    out = tmp_path / "corpus.db"
    ingest([tmp_path / "x.pdf"], out, parse=_parse)
    return out


def _embed(dim=32, seed=5):
    def embed(texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash((seed, t))) % (2**32))
            v = rng.standard_normal(dim).astype(np.float32)
            out.append((v / np.linalg.norm(v)).tolist())
        return out
    return embed


class TestRegistry:
    def test_defaults(self):
        assert providers.get_text_index().name == "fts5"
        assert providers.get_vector_index().name == "sqlite_vec"

    @pytest.mark.parametrize("name", ["fts5", "tantivy"])
    def test_text_lookup(self, name):
        assert providers.get_text_index(name).name == name

    @pytest.mark.parametrize("name", ["sqlite_vec", "usearch"])
    def test_vector_lookup(self, name):
        assert providers.get_vector_index(name).name == name

    def test_unknown_names_raise_with_options(self):
        with pytest.raises(ValueError, match="tantivy"):
            providers.get_text_index("lucene")
        with pytest.raises(ValueError, match="usearch"):
            providers.get_vector_index("faiss")


class TestSidecar:
    def test_path_is_next_to_artifact(self, corpus):
        conn = sqlite3.connect(corpus)
        assert providers.sidecar_dir(conn) == corpus.with_name(corpus.name + ".idx")
        conn.close()

    def test_in_memory_has_no_sidecar(self):
        conn = sqlite3.connect(":memory:")
        assert providers.sidecar_dir(conn) is None
        conn.close()


class TestTextProviders:
    def test_fts5_ready_without_build(self, corpus):
        conn = sqlite3.connect(corpus)
        assert providers.get_text_index("fts5").ready(conn)
        conn.close()

    def test_tantivy_not_ready_before_build(self, corpus):
        conn = sqlite3.connect(corpus)
        assert not providers.get_text_index("tantivy").ready(conn)
        conn.close()

    def test_tantivy_build_then_search(self, corpus):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        provider = providers.get_text_index("tantivy")
        report = provider.build(conn)
        assert report["rows"] > 0
        assert provider.ready(conn)
        hits = provider.search(conn, "revenue obligations", 5)
        assert hits
        conn.close()

    def test_field_set_matches_fts5(self, corpus):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        tan = providers.get_text_index("tantivy")
        tan.build(conn)
        a = tan.search(conn, "revenue obligations", 5)
        b = providers.get_text_index("fts5").search(conn, "revenue obligations", 5)
        assert a and b
        assert set(a[0]) == set(b[0])
        conn.close()

    def test_both_providers_find_a_unique_token(self, corpus):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        tan = providers.get_text_index("tantivy")
        tan.build(conn)
        for provider in (tan, providers.get_text_index("fts5")):
            hits = provider.search(conn, "QQZX9911", 5)
            assert hits, provider.name
            assert "QQZX9911" in hits[0]["text"]
        conn.close()

    def test_provenance_offsets_resolve_to_text(self, corpus):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        tan = providers.get_text_index("tantivy")
        tan.build(conn)
        hit = tan.search(conn, "QQZX9911", 1)[0]
        page = conn.execute("SELECT text FROM doc_text WHERE doc_id=? AND page=1",
                            (hit["doc_id"],)).fetchone()[0]
        assert page[hit["char_start"]:hit["char_end"]] == hit["text"]
        conn.close()

    def test_malformed_query_does_not_raise(self, corpus):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        tan = providers.get_text_index("tantivy")
        tan.build(conn)
        for query in ['unbalanced "quote', "AND OR", "))("]:
            assert isinstance(tan.search(conn, query, 5), list)
        conn.close()


class TestVectorProviders:
    def test_sqlite_vec_roundtrip(self, corpus):
        conn = sqlite3.connect(corpus)
        provider = providers.get_vector_index("sqlite_vec")
        assert not provider.ready(conn)
        provider.ensure(conn, _embed(), "toy")
        assert provider.ready(conn)
        row = conn.execute("SELECT chunk_id, text FROM chunks LIMIT 1").fetchone()
        assert provider.knn(conn, _embed()([row[1]])[0], 3)[0][0] == row[0]
        conn.close()

    def test_usearch_roundtrip(self, corpus):
        pytest.importorskip("usearch")
        conn = sqlite3.connect(corpus)
        provider = providers.get_vector_index("usearch")
        assert not provider.ready(conn)
        report = provider.ensure(conn, _embed(), "toy")
        assert report["vectors_indexed"] > 0
        assert provider.ready(conn)
        row = conn.execute("SELECT chunk_id, text FROM chunks LIMIT 1").fetchone()
        assert provider.knn(conn, _embed()([row[1]])[0], 3)[0][0] == row[0]
        conn.close()

    def test_providers_agree_on_small_corpus(self, corpus):
        """With a rescore pool larger than the corpus, both coarse passes are
        exhaustive, so any disagreement would be a bug rather than a
        recall/speed trade."""
        pytest.importorskip("usearch")
        conn = sqlite3.connect(corpus)
        sv = providers.get_vector_index("sqlite_vec")
        us = providers.get_vector_index("usearch")
        sv.ensure(conn, _embed(), "toy")
        us.ensure(conn, _embed(), "toy")
        query = _embed()(["revenue obligations and lease amount"])[0]
        exact = {c for c, _ in sv.knn(conn, query, 10, exact=True)}
        assert {c for c, _ in sv.knn(conn, query, 10)} == exact
        assert {c for c, _ in us.knn(conn, query, 10)} == exact
        conn.close()

    def test_shared_fp32_store_is_not_recomputed(self, corpus):
        """The second provider must reuse the first provider's vectors: a
        provider swap cannot mean paying the embedding bill twice."""
        pytest.importorskip("usearch")
        conn = sqlite3.connect(corpus)
        providers.get_vector_index("sqlite_vec").ensure(conn, _embed(), "toy")
        calls = {"n": 0}

        def counting(texts):
            calls["n"] += 1
            return _embed()(texts)

        report = providers.get_vector_index("usearch").ensure(conn, counting, "toy")
        assert calls["n"] == 0
        assert report["embedded"] == 0
        assert report["vectors_indexed"] > 0
        conn.close()

    def test_usearch_not_ready_without_index_file(self, corpus):
        pytest.importorskip("usearch")
        conn = sqlite3.connect(corpus)
        providers.get_vector_index("sqlite_vec").ensure(conn, _embed(), "toy")
        assert not providers.get_vector_index("usearch").ready(conn)
        conn.close()


class TestPacking:
    def test_pack_unpack_roundtrip(self, corpus, tmp_path):
        pytest.importorskip("tantivy")
        conn = sqlite3.connect(corpus)
        providers.get_text_index("tantivy").build(conn)
        conn.close()

        bundle = providers.pack(corpus)
        assert bundle.exists()
        dest = tmp_path / "restored"
        restored = providers.unpack(bundle, dest)
        assert restored.exists()

        conn = sqlite3.connect(restored)
        provider = providers.get_text_index("tantivy")
        assert provider.ready(conn)
        assert provider.search(conn, "QQZX9911", 3)
        conn.close()

    def test_pack_without_sidecar(self, corpus):
        bundle = providers.pack(corpus)
        assert bundle.exists()


class TestLadderIntegration:
    def test_rung2_through_provider(self, corpus):
        pytest.importorskip("tantivy")
        from rnsr.db.artifact import CorpusDB
        from rnsr.env.lazydoc import LazyDoc
        from rnsr.env.search import Ladder

        conn = sqlite3.connect(corpus)
        provider = providers.get_text_index("tantivy")
        provider.build(conn)
        with CorpusDB(corpus, mode="ro") as ro:
            manifest = ro.manifest_dict()
        ladder = Ladder(conn=conn, doc=LazyDoc(conn), manifest=manifest,
                        rpc=lambda m: {"ok": True}, text_provider=provider)
        hits = ladder._run_rung(2, "QQZX9911", 5)
        assert hits
        assert hits[0]["rung"] == 2
        assert hits[0]["kind"] == "chunk"
        assert "chunk_id" in hits[0]["provenance"]
        conn.close()
