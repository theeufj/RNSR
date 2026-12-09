"""Held-out real scanned-document benchmark loader and scan-authenticity validator.

The generated heterogeneous dense matter proved that OCR/VLM ingestion recovers
7/38 questions over raw fast-text extraction, but those scans were synthetic.
This loader ingests any caller-supplied directory of genuinely scanned public
paperwork (real scans, photos, skewed PDFs, stamps, multi-page tables) paired
with a ``questions.json`` file, and verifies before running that the supplied
PDFs/images genuinely lack a full native text layer so clean digital PDFs cannot
masquerade as scans.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rnsr.eval.datasets.base import EvalItem
from rnsr.ingest.dispatch import IMAGE_EXTENSIONS


@dataclass
class ScanAudit:
    total_files: int
    image_files: int
    pdf_pages_total: int
    pdf_pages_scanned: int
    pdf_pages_digital: int

    @property
    def scanned_share(self) -> float:
        denom = self.image_files + self.pdf_pages_total
        if denom == 0:
            return 0.0
        return (self.image_files + self.pdf_pages_scanned) / denom


def audit_scan_corpus(docs_dir: str | Path, *, min_text_chars: int = 50) -> ScanAudit:
    """Measure what fraction of pages in ``docs_dir`` lack a native text layer."""
    root = Path(docs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"scan corpus directory not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    image_files = 0
    pdf_total = 0
    pdf_scanned = 0
    for path in files:
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            image_files += 1
        elif suffix == ".pdf":
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(path))
            try:
                for pno in range(len(pdf)):
                    pdf_total += 1
                    tp = pdf[pno].get_textpage()
                    try:
                        text = (tp.get_text_bounded() or "").strip()
                    finally:
                        tp.close()
                    if len(text) < min_text_chars:
                        pdf_scanned += 1
            finally:
                pdf.close()
    return ScanAudit(
        total_files=len(files),
        image_files=image_files,
        pdf_pages_total=pdf_total,
        pdf_pages_scanned=pdf_scanned,
        pdf_pages_digital=pdf_total - pdf_scanned,
    )


def load_real_scans(
    corpus_dir: str | Path,
    *,
    min_scanned_share: float = 0.5,
    require_audit: bool = True,
) -> tuple[list[EvalItem], ScanAudit]:
    """Load a real-scan held-out benchmark from ``corpus_dir``.

    Expected layout:
      - ``corpus_dir/documents/``: scanned PDFs and/or page images (PNG/JPG/TIFF)
      - ``corpus_dir/questions.json``: JSON list of objects with keys
        ``qid``, ``question``, ``gold``, optional ``task_class``, ``expect``
        (``'value' | 'absent'``), ``source_files`` (relative paths under
        ``documents/``; defaults to all documents), and ``scan_traits``.
    """
    root = Path(corpus_dir)
    docs_dir = root / "documents"
    qpath = root / "questions.json"
    if not qpath.is_file():
        raise FileNotFoundError(f"missing benchmark questions file: {qpath}")
    audit = audit_scan_corpus(docs_dir)
    if require_audit and audit.scanned_share < min_scanned_share:
        raise ValueError(
            f"corpus scanned share {audit.scanned_share:.1%} is below required "
            f"{min_scanned_share:.0%}; supply genuine scanned PDFs/images"
        )
    all_docs = sorted(p for p in docs_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    raw_items = json.loads(qpath.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("questions.json must contain a nonempty list of items")
    items: list[EvalItem] = []
    for row in raw_items:
        rel_sources = row.get("source_files")
        if rel_sources:
            sources = [docs_dir / s for s in rel_sources]
            missing = [str(p) for p in sources if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"missing source_files for {row.get('qid')}: {missing}")
        else:
            sources = list(all_docs)
        items.append(EvalItem(
            qid=str(row["qid"]),
            question=str(row["question"]),
            gold=str(row["gold"]),
            task_class=str(row.get("task_class") or "scan_lookup"),
            sources=sources,
            expect=str(row.get("expect") or "value"),
            meta={"scan_traits": list(row.get("scan_traits") or [])},
        ))
    return items, audit
