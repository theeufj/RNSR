"""Shared intermediate representation between parsers and the SQLite writer.

Every parser rung (§3.1: docling → pdfplumber/camelot → vision) normalizes
to these types, so tables.py/chunk.py/validate.py are parser-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in page coordinates


@dataclass
class Element:
    """One layout element from the parsed document, in reading order."""

    kind: str                      # 'text' | 'heading' | 'caption' | 'list' | 'other'
    text: str
    page: int                      # 1-based
    bbox: BBox | None = None
    heading_level: int | None = None   # for kind == 'heading'


@dataclass
class RawTable:
    """A detected table as a raw string grid, before typing/coercion."""

    page: int                      # first page the table appears on
    header: list[str]
    rows: list[list[str | None]]
    bbox: BBox | None = None
    row_pages: list[int] | None = None    # per-row page when known (multi-page)
    row_bboxes: list[BBox | None] | None = None
    extractor: str = "docling"     # which fallback rung produced it (§3.1)
    caption: str | None = None     # nearest caption/heading text, machine-extracted
    kind: Literal["table", "text_lines"] = "table"
    row_extractors: list[str] | None = None

    @property
    def n_cols(self) -> int:
        return len(self.header)

    def row_page(self, i: int) -> int:
        return self.row_pages[i] if self.row_pages else self.page

    def row_bbox(self, i: int) -> BBox | None:
        if self.row_bboxes is not None:
            return self.row_bboxes[i]
        return self.bbox

    def row_extractor(self, i: int) -> str:
        return self.row_extractors[i] if self.row_extractors is not None else self.extractor


@dataclass
class RawFigure:
    """An embedded figure/chart/screenshot detected on a page (normalized top-left [0..1] bbox)."""

    page: int                      # 1-based
    bbox: BBox                     # (x0, y0, x1, y1) normalized to [0, 1] top-left origin
    area_frac: float               # (x1 - x0) * (y1 - y0)
    caption: str | None = None
    kind: str = "picture"


@dataclass
class ParsedDocument:
    """Normalized parser output for one source document."""

    doc_id: str
    source_path: str
    sha256: str
    n_pages: int
    parser: str
    elements: list[Element] = field(default_factory=list)
    tables: list[RawTable] = field(default_factory=list)
    figures: list[RawFigure] = field(default_factory=list)
    scanned_pages: list[int] = field(default_factory=list)  # no text layer; VLM candidates
    title: str | None = None
    doc_date: str | None = None
    author: str | None = None
    modified_at: str | None = None
    content_sha256: str | None = None
    parent_doc_id: str | None = None
    source_identity: str | None = None
    pending_attachments: list[tuple[str, bytes]] = field(default_factory=list)
    attachment_failures: list[dict] = field(default_factory=list)
    untranscribed_pages: list[int] | None = None  # None: no transcription attempted

    def page_text(self, page: int) -> str:
        return "\n".join(e.text for e in self.elements if e.page == page and e.text)
