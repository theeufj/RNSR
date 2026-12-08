"""Fast text-tier parser for corpus-scale ingest (the 18k-file regime).

pdfium text extraction: ~two orders of magnitude faster than Docling's
layout ML, no external binaries (pypdfium2 is already a dependency). Full
text retained per page — grep/FTS/verify/annotate all work. What is NOT
extracted: typed tables and heading structure. Structure stays an
accelerant (§1.3): Docling can be escalated per-document later for the
files the questions actually touch.
"""

from __future__ import annotations

from pathlib import Path

from rnsr.ingest.model import Element, ParsedDocument
from rnsr.ingest.parse import make_doc_id


def stat_identity(path: Path) -> str:
    """Identity from path+size+mtime — no byte reads (fable-replicate's own
    manifest scheme). Content-exact dedupe is traded for speed at scale."""
    import hashlib

    st = path.stat()
    return hashlib.sha256(
        f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


FAST_PARSER_NAME = "pdfium-fast"


def parse_pdf_fast(path: str | Path, doc_id: str | None = None, *,
                   content_hash: bool = True) -> ParsedDocument:
    """Fast text-tier parse.

    `content_hash=True` records a true sha256 of the file in
    ``documents.sha256``. This path previously wrote the stat-based identity
    into that column, which made the column's name a lie: a provenance pin
    that changes when a file is merely touched, and does not change when the
    bytes are edited in place. The stat identity is still computed and kept in
    the parser field for resume-time dedupe, which is what it is good for.
    Pass False to trade the byte read for speed at corpus scale.
    """
    import pypdfium2 as pdfium

    path = Path(path)
    pdf = pdfium.PdfDocument(str(path))
    try:
        elements: list[Element] = []
        scanned: list[int] = []
        n_pages = len(pdf)
        for pno in range(n_pages):
            page = pdf[pno]
            tp = page.get_textpage()
            try:
                text = tp.get_text_bounded() or ""
            finally:
                tp.close()
            if len(text.strip()) < 50:
                scanned.append(pno + 1)
            if text.strip():
                elements.append(Element("text", text, pno + 1))
        if content_hash:
            from rnsr.db.media import sha256_file

            identity = sha256_file(path)
        else:
            identity = stat_identity(path)
        return ParsedDocument(
            doc_id=doc_id or make_doc_id(path),
            source_path=str(path),
            sha256=identity,
            n_pages=n_pages or 1,
            parser=FAST_PARSER_NAME if content_hash else f"{FAST_PARSER_NAME}+stat",
            elements=elements,
            scanned_pages=scanned,
        )
    finally:
        pdf.close()
