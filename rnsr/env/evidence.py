"""Read-only source context for retrieved rows and exact quote offsets.

Headings come from retained chunk boundaries, not a nearby following heading
or a filename date. Table rows are located in canonical page text when possible;
otherwise page-level context is explicitly marked as ambiguous.
"""
from __future__ import annotations

import sqlite3
from collections import OrderedDict
from collections.abc import Callable

from rnsr.db.metadata import decode_table_schema
from rnsr.db.schema import quote_ident


def _quote_overlaps_table(conn: sqlite3.Connection, table: str, schema_json: str,
                          page: int, covered_lines: set[str], check=None) -> bool:
    """True when the quoted lines match a rendered row or header of ``table``."""
    if not covered_lines:
        return False
    columns = [c for c in decode_table_schema(schema_json).columns if not c.annotation]
    if not columns:
        return False
    header_line = " | ".join(c.name for c in columns).strip()
    if header_line in covered_lines:
        return True
    cols_sql = ", ".join(quote_ident(c.raw_col or c.name) for c in columns)
    try:
        cur = conn.execute(
            f"SELECT {cols_sql} FROM {quote_ident(table)} WHERE _page = ? LIMIT 500",
            (page,),
        )
    except sqlite3.Error:
        return False
    for row in cur:
        if check:
            check()
        rendered = " | ".join("" if v is None else str(v) for v in row).strip()
        if rendered and rendered in covered_lines:
            return True
    return False


def bind_table_evidence(conn: sqlite3.Connection, report: dict, *, batch: bool = False, check=None) -> dict:
    """Attach table quality from the parent's source snapshot, never child metadata.

    Calculation and classification proofs bind an exact source table. Quotes
    whose covered lines match a rendered row of a table on that page are bound
    as ``source``; prose quotes on the same page that do not overlap any table
    row remain ``quoted_page_candidate`` so unchecked tables do not penalize
    unrelated prose quotes.
    """
    if batch:
        return {qid: bind_table_evidence(conn, field, check=check)
                for qid, field in report.items() if isinstance(field, dict)}
    tables: dict[str, dict] = {}

    def add(table, binding):
        if check:
            check()
        row = conn.execute("SELECT table_name,status FROM manifest_tables WHERE table_name=?",
                           (table,)).fetchone()
        existing = tables.get(table)
        if existing is None or (existing["binding"] != "source" and binding == "source"):
            tables[table] = {"table": table, "status": row[1] if row else "unknown",
                             "binding": binding}

    for record in report.get("records") or []:
        source = record.get("source") if isinstance(record, dict) else None
        if isinstance(source, dict) and isinstance(source.get("table"), str):
            add(source["table"], "source")
        if isinstance(record, dict) and record.get("kind") == "aggregate":
            for table in record.get("tables") or []:
                if isinstance(table, str):
                    add(table, "source")
    classification = report.get("classification") or {}
    if isinstance(classification.get("table"), str):
        add(classification["table"], "source")
    for quote in report.get("quotes") or []:
        if not isinstance(quote, dict) or not quote.get("matched"):
            continue
        for match in quote.get("matches") or [quote]:
            if check:
                check()
            start, end = match.get("char_start"), match.get("char_end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            pages = conn.execute(
                "SELECT page, char_start, text FROM doc_text WHERE doc_id=? AND char_start<? AND char_end>?",
                (match.get("doc_id"), end, start)).fetchall()
            for page, page_start, page_text in pages:
                rel_start = max(0, start - page_start)
                rel_end = min(len(page_text), end - page_start)
                line_start = page_text.rfind("\n", 0, rel_start) + 1
                line_end = page_text.find("\n", rel_end)
                if line_end < 0:
                    line_end = len(page_text)
                covered_lines = {
                    line.strip() for line in page_text[line_start:line_end].splitlines()
                    if line.strip()
                }
                for table, status, schema_json in conn.execute(
                    "SELECT table_name,status,schema_json FROM manifest_tables WHERE doc_id=? AND "
                    "(page_start IS NULL OR (page_start<=? AND coalesce(page_end,page_start)>=?))",
                    (match.get("doc_id"), page, page)).fetchall():
                    if check:
                        check()
                    binding = (
                        "source"
                        if _quote_overlaps_table(conn, table, schema_json, page, covered_lines, check=check)
                        else "quoted_page_candidate"
                    )
                    existing = tables.get(table)
                    if existing is None or (existing["binding"] != "source" and binding == "source"):
                        tables[table] = {"table": table, "status": status, "binding": binding}
    return {**report, "source_tables": [tables[name] for name in sorted(tables)]}


class SourceContext:
    def __init__(self, conn: sqlite3.Connection, doc=None, *, check: Callable[[], None] | None = None):
        self.conn = conn
        self._doc = doc
        self._check = check
        self._cache: OrderedDict[str, tuple] = OrderedDict()

    def _checked(self, values):
        for value in values:
            if self._check is not None:
                self._check()
            yield value
        if self._check is not None:
            self._check()

    def _find(self, text, needle, start=0):
        if self._check is None:
            return text.find(needle, start)
        # Search large retained pages in overlapping bounded windows so Python
        # work cooperates with the same parent deadline as its SQLite reads.
        while start <= len(text) - len(needle):
            self._check()
            offset = text.find(needle, start, start + 65536 + len(needle) - 1)
            if offset >= 0:
                return offset
            start += 65536
        self._check()
        return -1

    def _metadata(self, doc_id: str):
        if self._check is not None:
            self._check()
        if doc_id not in self._cache:
            source = self.conn.execute(
                "SELECT source_path FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
            if source is None:
                raise KeyError(doc_id)
            pages = list(self._checked(self.conn.execute(
                "SELECT page,char_start,char_end FROM doc_text WHERE doc_id=? ORDER BY page",
                (doc_id,))))
            sections: list[dict] = []
            for start, end, heading in self._checked(self.conn.execute(
                "SELECT char_start,char_end,heading_path FROM chunks "
                    "WHERE doc_id=? ORDER BY char_start,chunk_id", (doc_id,))):
                if sections and sections[-1]['heading_path'] == heading and start <= sections[-1]['char_end']:
                    sections[-1]['char_end'] = max(end, sections[-1]['char_end'])
                else:
                    sections.append({'heading_path': heading, 'char_start': start, 'char_end': end})
            self._cache[doc_id] = (source[0], pages, sections)
            while len(self._cache) > 32:
                self._cache.popitem(last=False)
        self._cache.move_to_end(doc_id)
        return self._cache[doc_id]

    def __call__(self, doc_id: str | None = None, *, char_start: int | None = None,
                 char_end: int | None = None, page: int | None = None,
                 table: str | None = None, rowid: int | None = None,
                 max_chars: int = 600) -> dict:
        if self._check is not None:
            self._check()
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 1 <= max_chars <= 4000:
            raise ValueError('max_chars must be an integer between 1 and 4000')
        if table is not None:
            if doc_id is not None or char_start is not None or char_end is not None or page is not None:
                raise ValueError('use either a table/rowid or a document/span/page')
            return self._table(table, rowid, max_chars)
        if doc_id is None:
            raise ValueError('source_context requires doc_id or table')
        source, pages, sections = self._metadata(doc_id)
        if page is not None:
            selected = next((p for p in self._checked(pages) if p[0] == page), None)
            if selected is None:
                raise ValueError('page does not exist in document')
            if char_start is None:
                char_start, char_end = selected[1:]
        if char_start is None:
            raise ValueError('supply char_start/char_end or page')
        char_end = char_start + 1 if char_end is None else char_end
        if (isinstance(char_start, bool) or isinstance(char_end, bool)
                or not isinstance(char_start, int) or not isinstance(char_end, int)
                or not 0 <= char_start < char_end <= (pages[-1][2] if pages else 0)):
            raise ValueError('invalid canonical source span')
        relevant = [s.copy() for s in self._checked(sections)
                    if s['char_start'] < char_end and s['char_end'] > char_start]
        heading_paths = list(dict.fromkeys(s['heading_path'] for s in self._checked(relevant) if s['heading_path']))
        # A snippet never crosses a section boundary just to include a nearby
        # year. If the submitted span itself crosses sections, expose both.
        lower = relevant[0]['char_start'] if relevant else 0
        upper = relevant[-1]['char_end'] if relevant else pages[-1][2]
        start = max(lower, char_start - min(150, max_chars // 4))
        end = min(upper, max(char_end, start + max_chars), start + max_chars)
        if self._doc is not None:
            text = self._doc[doc_id][start:end]
        else:
            text = ''.join(row[0] for row in self._checked(self.conn.execute(
                "SELECT text FROM doc_text WHERE doc_id=? AND char_start<? AND char_end>? ORDER BY page",
                (doc_id, end, start))))
            first_page = next(p for p in self._checked(pages) if p[1] <= start < p[2])
            text = text[start - first_page[1]:end - first_page[1]]
        actual_page = next(p[0] for p in self._checked(pages) if p[1] <= char_start < p[2])
        page_row = next(p for p in self._checked(pages) if p[0] == actual_page)
        page_start, page_end = page_row[1], page_row[2]
        page_headings = list(dict.fromkeys(
            s['heading_path'] for s in self._checked(sections)
            if s['heading_path'] and s['char_start'] <= char_start and s['char_end'] > page_start
        ))
        table_header = self._table_header(doc_id, actual_page, page_start, page_end,
                                          char_start, char_end, lower, text)
        if self._check is not None:
            self._check()
        result = {'doc_id': doc_id, 'source_path': source, 'page': actual_page,
                  'char_start': char_start, 'char_end': char_end,
                  'heading_paths': heading_paths, 'sections': relevant,
                  'text': text, 'text_char_start': start, 'text_char_end': start + len(text)}
        if page_headings and page_headings != heading_paths:
            result['page_headings'] = page_headings
        if table_header:
            result['table_header'] = table_header
        try:
            has_figs = bool(self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='figures'"
            ).fetchone())
            if has_figs:
                n_figs = int(self.conn.execute(
                    "SELECT COUNT(*) FROM figures WHERE doc_id=? AND page=?",
                    (doc_id, actual_page),
                ).fetchone()[0] or 0)
                if n_figs > 0:
                    result['page_figures'] = n_figs
        except sqlite3.Error:
            pass
        return result

    def _table_header(self, doc_id: str, page: int, page_start: int, page_end: int,
                      char_start: int, char_end: int, lower: int, snippet: str) -> str | None:
        """Capture a table's column/unit header lines on the same page within the
        same section when the surrounding snippet starts below them."""
        sec_start = max(lower, page_start)
        if char_start <= sec_start:
            return None
        if self._doc is not None:
            page_text = self._doc[doc_id][page_start:page_end]
        else:
            row = self.conn.execute(
                "SELECT text FROM doc_text WHERE doc_id=? AND page=?", (doc_id, page)
            ).fetchone()
            page_text = row[0] if row else ""
        if not page_text:
            return None
        sec_rel = max(0, sec_start - page_start)
        rel_start = max(sec_rel, min(len(page_text), char_start - page_start))
        rel_end = max(rel_start, min(len(page_text), char_end - page_start))
        line_end = page_text.find('\n', rel_end)
        if line_end < 0:
            line_end = len(page_text)
        lines = page_text[sec_rel:line_end].splitlines()
        if not lines:
            return None
        # Only activate when the matched line (or its immediate predecessor) is a table row.
        match_line_idx = len(page_text[sec_rel:rel_start].splitlines()) - 1
        match_line_idx = max(0, min(match_line_idx, len(lines) - 1))
        if '|' not in lines[match_line_idx] and not (
            match_line_idx > 0 and '|' in lines[match_line_idx - 1]
        ):
            return None
        # Walk upward to the top pipe-delimited line of this table block.
        top_idx = match_line_idx
        while top_idx > 0 and '|' in lines[top_idx - 1]:
            top_idx -= 1
        header_lines: list[str] = []
        # Include up to 2 short preceding title/unit lines (never long prose paragraphs).
        probe = top_idx - 1
        prefix: list[str] = []
        while probe >= 0 and len(prefix) < 2:
            candidate = lines[probe].strip()
            if not candidate:
                probe -= 1
                continue
            if len(candidate) > 200:
                break
            prefix.append(candidate)
            probe -= 1
        header_lines.extend(reversed(prefix))
        if top_idx < match_line_idx:
            header_lines.append(lines[top_idx].strip())
        # Filter out lines already wholly visible in the snippet to avoid noise.
        missing = [ln for ln in header_lines if ln and ln not in snippet]
        if not missing:
            return None
        return "\n".join(header_lines)[:600]

    def _table(self, table: str, rowid: int | None, max_chars: int) -> dict:
        meta = self.conn.execute(
            "SELECT doc_id,title,page_start,page_end,schema_json FROM manifest_tables WHERE table_name=?",
            (table,)).fetchone()
        if meta is None:
            raise KeyError(table)
        doc_id, title, page, page_end, schema_json = meta
        locations: list[dict] = []
        if rowid is not None:
            cur = self.conn.execute(f'SELECT * FROM {quote_ident(table)} WHERE rowid=?', (rowid,))
            row = cur.fetchone()
            if row is None:
                raise KeyError((table, rowid))
            record = dict(zip((d[0] for d in cur.description), row, strict=True))
            page = record.get('_page') or page
            columns = [c for c in decode_table_schema(schema_json).columns if not c.annotation]
            values = [record.get(c.raw_col or c.name) for c in columns]
            needle = ' | '.join('' if v is None else str(v) for v in values)
            for base, text in self._checked(self.conn.execute(
                    'SELECT char_start,text FROM doc_text WHERE doc_id=? AND page=?', (doc_id, page))):
                offset = self._find(text, needle) if needle.strip(' |') else -1
                while offset >= 0 and len(locations) < 8:
                    end = offset + len(needle)
                    # Match the whole canonical row: a value 51 must not be
                    # "located" in an unrelated row whose value is 5198.
                    if ((offset == 0 or text[offset - 1] == '\n')
                            and (end == len(text) or text[end] == '\n')):
                        locations.append(self(doc_id, char_start=base + offset,
                                              char_end=base + end, max_chars=max_chars))
                    offset = self._find(text, needle, offset + 1)
        context = locations[0].copy() if len(locations) == 1 else self(doc_id, page=page, max_chars=max_chars)
        context.update(table=table, title=title, page_start=page, page_end=page_end,
                       rowid=rowid, row_location='exact' if len(locations) == 1 else 'page_only',
                       row_locations=locations)
        return context
