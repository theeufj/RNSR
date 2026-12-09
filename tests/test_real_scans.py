"""Tests for the held-out real scanned-document benchmark loader."""

from __future__ import annotations

import json

import pytest

from rnsr.eval.datasets.real_scans import audit_scan_corpus, load_real_scans

PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d4944415478da636000000002000154a24f470000000049454e44ae426082"
)


def test_load_real_scans_verifies_image_scan_share(tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "invoice_001.png").write_bytes(PNG_1X1)
    (docs / "invoice_002.png").write_bytes(PNG_1X1)
    (tmp_path / "questions.json").write_text(json.dumps([
        {
            "qid": "rs_01",
            "question": "What is the total amount on invoice 001?",
            "gold": "$1,250.00",
            "task_class": "scan_total",
            "source_files": ["invoice_001.png"],
            "scan_traits": ["skew", "stamp"],
        },
        {
            "qid": "rs_02",
            "question": "Is there a wire transfer confirmation?",
            "gold": "",
            "expect": "absent",
        },
    ]), encoding="utf-8")

    items, audit = load_real_scans(tmp_path)
    assert audit.image_files == 2 and audit.scanned_share == 1.0
    assert len(items) == 2
    assert items[0].sources == [docs / "invoice_001.png"]
    assert items[0].meta["scan_traits"] == ["skew", "stamp"]
    assert len(items[1].sources) == 2 and items[1].expect == "absent"


def test_load_real_scans_rejects_digital_text_pdfs(tmp_path):
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    docs = tmp_path / "documents"
    docs.mkdir()
    pdf_path = docs / "clean_digital.pdf"
    c = reportlab.Canvas(str(pdf_path))
    c.drawString(72, 720, "This is a clean digital PDF with a full embedded text layer and plenty of text.")
    c.save()
    (tmp_path / "questions.json").write_text(json.dumps([
        {"qid": "q1", "question": "Q?", "gold": "A"},
    ]), encoding="utf-8")

    audit = audit_scan_corpus(docs)
    assert audit.pdf_pages_total == 1 and audit.pdf_pages_scanned == 0
    with pytest.raises(ValueError, match="scanned share"):
        load_real_scans(tmp_path, min_scanned_share=0.5)
