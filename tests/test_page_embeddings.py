"""Unit tests for multimodal page-image embeddings and sandbox search_pages()."""
from __future__ import annotations

import base64
import sqlite3

import pytest

from rnsr.db.artifact import CorpusDB
from rnsr.env.page_embeddings import PageEmbeddingStore
from rnsr.env.sandbox import SandboxedRepl
from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.pipeline import ingest


@pytest.fixture
def two_page_pdf_corpus(tmp_path):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    pdf_path = tmp_path / "charts.pdf"
    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(pdf_path), pagesize=LETTER).build([
        Paragraph("Page 1: Cover page text.", styles["BodyText"]),
        PageBreak(),
        Paragraph("Page 2: Revenue pie chart for 1981-2002.", styles["BodyText"]),
    ])

    def parse(path):
        return ParsedDocument(
            doc_id="charts", source_path=str(path), sha256="b" * 64, n_pages=2, parser="test",
            elements=[
                Element("text", "Page 1: Cover page text.", 1),
                Element("text", "Page 2: Revenue pie chart for 1981-2002.", 2),
            ],
            tables=[],
        )

    db_path = tmp_path / "corpus.db"
    ingest([pdf_path], db_path, parse=parse)
    return db_path


def test_page_embedding_store_caches_and_ranks_pages(two_page_pdf_corpus, tmp_path):
    vec_db = tmp_path / "corpus.vec.db"
    calls = []

    def embed_images(pngs):
        calls.append(len(pngs))
        # Page 1 -> [1, 0], Page 2 -> [0, 1]
        return [[1.0, 0.0], [0.0, 1.0]][: len(pngs)]

    with CorpusDB(two_page_pdf_corpus, mode="ro") as corpus:
        vconn = sqlite3.connect(str(vec_db))
        try:
            store = PageEmbeddingStore(corpus.conn, vconn)
            s1 = store.ensure(embed_images, "gemini-embedding-2")
            assert s1 == {"embedded": 2, "cached": 0, "model": "gemini-embedding-2"}
            assert calls == [2]

            # Second call hits cache with zero new embeds.
            s2 = store.ensure(embed_images, "gemini-embedding-2")
            assert s2 == {"embedded": 0, "cached": 2, "model": "gemini-embedding-2"}
            assert calls == [2]

            hits = store.search([0.05, 0.99], model="gemini-embedding-2", k=2)
            assert hits[0]["doc_id"] == "charts" and hits[0]["page"] == 2
            assert hits[1]["page"] == 1
        finally:
            vconn.close()


async def test_search_pages_integrates_with_view_page_in_sandbox(two_page_pdf_corpus):
    img_calls = []

    async def mock_embed(req):
        return {"vectors": [[0.0, 1.0] for _ in req["texts"]]}

    async def mock_embed_images(req):
        pngs = [base64.b64decode(b) for b in req["images_b64"]]
        assert all(p[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
        img_calls.append(len(pngs))
        return {"vectors": [[1.0, 0.0], [0.0, 1.0]][: len(pngs)]}

    async def mock_vision(req):
        return {"observation": f"Chart on page {req['page']}: 1981, 2002", "model": "mock-vis"}

    handlers = {"embed": mock_embed, "embed_images": mock_embed_images, "vision": mock_vision}
    async with SandboxedRepl(rpc_handlers=handlers) as repl:
        await repl.start(mode="docdb", corpus_db=str(two_page_pdf_corpus),
                         init_extra={"embed_model": "gemini-embedding-2"})
        cell = await repl.exec_cell(
            "hits = search_pages('pie chart years', k=2)\n"
            "assert hits[0]['page'] == 2, hits\n"
            "v = view_page(hits[0]['doc_id'], hits[0]['page'], 'Read pie chart', detail='high')\n"
            "FINAL('1981, 2002', views=[v['id']])"
        )
        assert cell.ok, cell.error
        assert img_calls == [2]
        assert cell.final["verification"]["views"][0]["page"] == 2
