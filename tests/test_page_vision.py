"""End-to-end tests for parent-brokered on-demand page vision (view_page)."""
from __future__ import annotations

import base64
import hashlib
import json

import pytest

from rnsr.config import Settings
from rnsr.env.sandbox import SandboxedRepl
from rnsr.harness.budget import BudgetLedger
from rnsr.harness.claim_review import review_final
from rnsr.harness.evidence import assign_tier, from_final
from rnsr.harness.routing import select_mode
from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.pipeline import ingest
from rnsr.llm.mock import MockLLM


@pytest.fixture
def pdf_corpus(tmp_path):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    pdf_path = tmp_path / "report.pdf"
    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(pdf_path), pagesize=LETTER).build([
        Paragraph("Page 1: Cover summary with embedded chart.", styles["BodyText"]),
        PageBreak(),
        Paragraph("Page 2: Appendix text.", styles["BodyText"]),
    ])

    def parse(path):
        return ParsedDocument(
            doc_id="report", source_path=str(path), sha256="a" * 64, n_pages=2, parser="test",
            elements=[
                Element("text", "Page 1: Cover summary with embedded chart.", 1),
                Element("text", "Page 2: Appendix text.", 2),
            ],
            tables=[],
        )

    db_path = tmp_path / "corpus.db"
    ingest([pdf_path], db_path, parse=parse)
    return db_path


async def test_view_page_renders_pdf_and_backs_final_answer(pdf_corpus):
    seen = []

    async def mock_vision(req):
        raw = base64.b64decode(req["image_png_b64"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert hashlib.sha256(raw).hexdigest() == req["png_sha256"]
        seen.append((req["doc_id"], req["page"], req["prompt"]))
        return {"observation": "Pie chart years: 1981, 1982, 2001, 2002.", "model": "mock-vision"}

    async with SandboxedRepl(rpc_handlers={"vision": mock_vision}) as repl:
        await repl.start(mode="docdb", corpus_db=str(pdf_corpus))
        cell = await repl.exec_cell(
            "v = view_page('report', 1, 'List the years in the pie chart.')\n"
            "FINAL(\"['1981', '1982', '2001', '2002']\", views=[v['id']])"
        )
        assert cell.ok, cell.error
        assert seen == [("report", 1, "List the years in the pie chart.")]
        ver = cell.final["verification"]
        assert ver["check"] == "page_vision" and ver["passed"] is True
        assert len(ver["views"]) == 1 and ver["views"][0]["doc_id"] == "report"

        # Forged view id must be rejected by parent.
        forged = await repl.exec_cell("FINAL('fake', views=['view_999'])")
        assert not forged.ok and "unknown page vision id" in forged.error

        # Out-of-range page must be rejected.
        oob = await repl.exec_cell("view_page('report', 99, 'Check page 99')")
        assert not oob.ok and "exceeds" in oob.error

    # Vision evidence flows into claim_review and AnswerEvidence without zero_quotes penalty.
    sub = MockLLM(default=json.dumps({"reviews": [{
        "field_id": "f0", "verdict": "supported", "evidence_ids": ["f0v0"],
        "reason": "The rendered page image shows the four chart years.",
    }]}))
    rev = await review_final(cell.final, [("q1", "What years appear in the pie chart?")],
                             batch=False, client=sub, model="sub", ledger=BudgetLedger())
    assert rev["fields"][0]["verdict"] == "supported"
    sent = json.loads(sub.calls[0]["prompt"])["fields"][0]
    assert sent["evidence"][0]["kind"] == "page_vision" and sent["evidence"][0]["page"] == 1

    ev = from_final({**cell.final, "claim_review": {"status": "supported"}}, claim_review_required=True)
    assert not ev.zero_quotes and ev.docs_cited == ["report"]
    assert assign_tier(ev) == "high"


def test_auto_routing_escalates_visual_questions_to_docdb():
    clean_small = {"health": {"grade": "ok"}, "chunk_stats": {"total_chars": 25_000}, "tables": []}
    assert select_mode(["Who signed the cover letter?"], clean_small, Settings(routing_mode="auto")) == "lean"
    assert select_mode(["What colors appear in the pie chart on page 3?"], clean_small, Settings(routing_mode="auto")) == "docdb"
    assert select_mode(
        ["Highlight the parts (if any) of this contract related to Uncapped Liability."],
        clean_small, Settings(routing_mode="auto"),
    ) == "docdb"


async def test_view_pages_batches_parallel_triage_and_high_detail_zoom(pdf_corpus):
    seen = []

    async def mock_vision(req):
        seen.append((req["page"], req["detail"]))
        return {"observation": f"page {req['page']} ({req['detail']})", "model": "mock-vision"}

    async with SandboxedRepl(rpc_handlers={"vision": mock_vision}) as repl:
        await repl.start(mode="docdb", corpus_db=str(pdf_corpus))
        cell = await repl.exec_cell(
            "vs = view_pages('report', [1, 2], 'Find charts.', detail='fast')\n"
            "zoom = view_page('report', 1, 'Read chart.', detail='high')\n"
            "FINAL('Chart read.', views=[zoom['id']])"
        )
        assert cell.ok, cell.error
        assert sorted(seen[:2]) == [(1, "fast"), (2, "fast")]
        assert seen[2] == (1, "high")
        assert cell.final["verification"]["views"][0]["dpi"] == 220
        assert cell.final["verification"]["views"][0]["detail"] == "high"


async def test_concurrent_view_pages_across_two_sessions_is_pdfium_safe(pdf_corpus):
    async def mock_vision(req):
        return {"observation": f"p{req['page']}", "model": "mock-vision"}

    async def worker():
        async with SandboxedRepl(rpc_handlers={"vision": mock_vision}) as repl:
            await repl.start(mode="docdb", corpus_db=str(pdf_corpus))
            res = await repl.exec_cell("vs = view_pages('report', [1, 2, 1, 2, 1, 2], 'scan')\nprint(len(vs))")
            assert res.ok and res.stdout.strip() == "6", res.error

    import asyncio

    await asyncio.gather(worker(), worker())


async def test_figures_table_view_region_and_compare_pages(tmp_path):
    import sqlite3

    from PIL import Image
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    from rnsr.db.artifact import CorpusDB
    from rnsr.env.evidence import SourceContext
    from rnsr.ingest.model import RawFigure

    pdf_path = tmp_path / "slides.pdf"
    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(pdf_path), pagesize=LETTER).build([
        Paragraph("Slide 1: Airbus activity within first 4 hours.", styles["BodyText"]),
        PageBreak(),
        Paragraph("Slide 2: Logo comparison page.", styles["BodyText"]),
    ])

    def parse(path):
        return ParsedDocument(
            doc_id="slides", source_path=str(path), sha256="c" * 64, n_pages=2, parser="test",
            elements=[
                Element("text", "Slide 1: Airbus activity within first 4 hours.", 1),
                Element("text", "Slide 2: Logo comparison page.", 2),
            ],
            tables=[],
            figures=[
                RawFigure(page=1, bbox=(0.5, 0.5, 0.95, 0.9), area_frac=0.18, caption="Airbus.com Hour 3"),
                RawFigure(page=2, bbox=(0.1, 0.2, 0.8, 0.7), area_frac=0.35, caption="Facebook logo"),
            ],
        )

    db_path = tmp_path / "slides.db"
    ingest([pdf_path], db_path, parse=parse)

    with CorpusDB(db_path, mode="ro") as db:
        m = db.manifest_dict()
        assert m["figures"]["total"] == 2
        assert len(m["figures"]["pages"]) == 2
        ctx = SourceContext(db.conn)("slides", char_start=0, char_end=15)
        assert ctx["page_figures"] == 1

    region_sizes = []
    compared = []

    async def mock_vision(req):
        import io

        raw = base64.b64decode(req["image_png_b64"])
        img = Image.open(io.BytesIO(raw))
        region_sizes.append(img.size)
        return {"observation": "Caption says (Airbus.com Hour 3).", "model": "mock-vis"}

    async def mock_vision_many(req):
        compared.append((len(req["images_png_b64"]), req["labels"]))
        return {"observation": "Both logos are identical.", "model": "mock-vis"}

    handlers = {"vision": mock_vision, "vision_many": mock_vision_many}
    async with SandboxedRepl(rpc_handlers=handlers) as repl:
        await repl.start(mode="docdb", corpus_db=str(db_path))
        r1 = await repl.exec_cell(
            "rows = db.execute('SELECT page, fig_idx, caption FROM figures ORDER BY page').fetchall()\n"
            "assert len(rows) == 2, rows\n"
            "v = view_region('slides', 1, fig_idx=1, prompt='Read caption', dpi=300, grid=True)\n"
            "FINAL('3 hours', views=[v['id']])"
        )
        assert r1.ok, r1.error
        assert r1.final["verification"]["views"][0]["dpi"] == 300
        assert r1.final["verification"]["views"][0]["grid"] is True
        assert region_sizes and region_sizes[0][0] > 400  # 300 DPI crop has crisp pixels

        r2 = await repl.exec_cell(
            "c = compare_pages([('slides', 1), {'doc_id': 'slides', 'page': 2, 'fig_idx': 1}], 'Compare logos')\n"
            "FINAL('Yes, consistent.', views=[c['id']])"
        )
        assert r2.ok, r2.error
        assert compared == [(2, ["[Image 1: doc=slides, page=1]", "[Image 2: doc=slides, page=2, fig=1]"])]
        assert len(r2.final["verification"]["views"][0]["pages"]) == 2

    # Verify claim_review forwards page_figures from SourceContext.
    with sqlite3.connect(str(db_path)) as conn:
        sc = SourceContext(conn)("slides", char_start=0, char_end=15)
    sub = MockLLM(default=json.dumps({"reviews": [{
        "field_id": "f0", "verdict": "insufficient", "evidence_ids": ["f0q0m0"],
        "reason": "Page has an uninspected embedded figure.",
    }]}))
    rev = await review_final(
        {"value": "4 hours", "verification": {"passed": True, "check": "lexical_source_match",
         "quotes": [{"quote": "Slide 1", "matched": True, "doc_id": "slides", "char_start": 0,
                     "char_end": 7, "source_context": sc}]}},
        [("q1", "In how many hours did Airbus add a pop-up?")],
        batch=False, client=sub, model="sub", ledger=BudgetLedger(),
    )
    sent_ev = json.loads(sub.calls[0]["prompt"])["fields"][0]["evidence"][0]
    assert sent_ev["page_figures"] == 1
    assert rev["fields"][0]["verdict"] == "insufficient"



