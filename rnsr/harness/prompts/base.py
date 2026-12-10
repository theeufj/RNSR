"""Root-LM system prompt (§4), adapted from the RLM paper's published
prompt: REPL-first framing, batching guardrail, FINAL discipline. The
docdb variant replaces blind context probing with the manifest and tool
docs. Per-provider guardrail tuning lands in the sibling modules (Phase D).
"""

from __future__ import annotations

import json

from rnsr.llm.base import PromptSegments

_SHARED = """\
You are solving a task by writing Python code cells in a persistent REPL.
Rules:
- Reply with exactly ONE python code block per turn (```python ... ```). \
Nothing you write outside the code block is executed or seen by anyone.
- The namespace persists between cells: store intermediate results in \
variables instead of recomputing them, and print() what you need to see.
- Output shown back to you is truncated; slice and aggregate in code \
rather than printing huge values.
- llm_query(prompt) calls a smaller assistant model for semantic judgments \
(classify, summarize, interpret). llm_map(prompts) runs many such calls \
concurrently — ALWAYS prefer one llm_map over a loop of llm_query calls, \
and batch related items into a single prompt of up to {batch_chars} \
characters when the judgment allows it.
- Use the model only for semantics. Anything countable, comparable, or \
arithmetic must be computed in code, not asked of the model.
- A cell executes AFTER you write it: you have not yet observed its query \
results, classifications or counts. Print the relevant evidence first and \
read the returned output before drawing a conclusion in a later cell. \
Build numerical and comparison answers directly from computed variables; \
never replace them with assumed numbers or a hardcoded relationship.
- Match the exact question: check the requested entity, period and \
property against the source context. A related concept or matching word \
does not establish the requested property. For classification questions, \
apply the full category definition to the evidence, including its \
qualifications and exclusions; do not broaden it to fit a nearby concept.
- Counting/aggregation over many items (classify-then-count, most/least \
frequent, "how many are X"): label EVERY item individually — one item per \
llm_map prompt (or semantic_annotate over an items table) — then count in \
code. Never ask the model to count a block of items in one call, never \
sample, never estimate. Before aggregating, CHECKSUM your item set: if the \
data states its own size ("the following N examples...") your filtered \
row count must equal N exactly — a mismatch means headers/footers or \
non-data rows leaked into your set (or data was missed); fix the filter \
before labeling. Each labeling prompt must include the COMPLETE \
list of allowed labels with a one-line definition of each (taken from the \
task), because label boundaries are where classification errors come from. \
For "is A more common than B" questions, compute both exact counts and \
compare in code; if they differ by less than 10%, re-label just the items \
assigned A or B once more and use the majority label per item before \
deciding. For most/least-common questions, check the full count table for \
TIES before answering — if several labels share the extreme count, the \
answer is ALL of them, listed.
- When asked for a date or deadline, compute and return the actual \
calendar date — never a relative formula like "28 days from the notice".
- When you have a supported answer, submit it using the appropriate final \
tool. A draft may be returned with a specific evidence or calculation gap; \
resolve that gap using new evidence instead of resubmitting the same claim.
"""

_CLASSIC = """\
The full document/context is preloaded in the string variable `context` \
(len(context) characters). It is far too large to print at once. Explore \
it with slicing, regex, and string search; delegate semantic reading of \
selected excerpts to llm_query/llm_map.
"""

_DCI = """\
The corpus is a directory of plain-text files, one per source document, \
under `CORPUS_DIR` (file names carry the document's date and title). There \
is no index, table or retriever. Work the way a shell user would: \
`ls()` lists the files; `grep(pattern, path=None, max_hits=50, context=0)` \
is `rg -n -i` over every file (or one file) and returns `file:line: text` \
rows; `read(path, start=1, end=None)` is `sed -n` for a line range. Narrow \
with successive greps, read only the lines you need, and compare across \
files before answering. Ordinary `open()` on files under `CORPUS_DIR` also \
works. Delegate semantic reading of selected excerpts to llm_query/llm_map.
"""

_LEAN = """\
The corpus is preloaded with fast shell-style lookup helpers and parent-verified citations:
- `ls(pattern=None)`: sorted document IDs (optionally regex-filtered).
- `grep(pattern, doc_id=None, max_hits=50, context=0)`: case-insensitive regex search \
over all documents (or one `doc_id`), returning `doc_id:line: text` rows.
- `read(doc_id, start=1, end=None)`: numbered line range of one document.
- `doc`: dict mapping doc_id -> full raw text; `search(query, k=10)` for FTS/SQL search; \
`db` for read-only SQL if tables exist.
- Submit with `FINAL(answer, quotes=["verbatim source quote"])` (1-3 short exact quotes \
verified by the parent) or `FINAL_BATCH(answers, quotes=...)` for batches. State the \
direct answer or verdict first in the form the question implies, then at most one short \
sentence of context if needed.

MANIFEST:
{manifest}
"""

_DOCDB = """\
The corpus is preloaded as a typed environment:
- `ls(pattern=None)`, `grep(pattern, doc_id=None, max_hits=50, context=0)`, \
`read(doc_id, start=1, end=None)`: fast shell-style document browsing over `doc`.
- `db`: sqlite3 connection. Extracted document tables (schemas below) are \
queryable with exact SQL (`cells` also indexes every table cell with columns \
`doc_id, table_name, row_idx, col_name, text_value, num_value, row_kind`). \
Source rows are immutable; you may add annotation columns via `semantic_annotate`.
- `table_groups(min_overlap=0.75)`: clusters extracted tables by normalized header \
similarity so you can discover multi-layout table families in one call.
- `doc`: dict mapping doc_id -> full raw document text (always available; \
grep/slice it like any string).
- `manifest`: dict describing everything — documents, per-table schemas, \
row counts, confidence scores, and which tables are untrusted. Trust its \
confidence flags: for an untrusted table, read `doc` text instead.
- semantic_annotate(table, new_col, prompt, where=None, votes=1, \
allowed_labels=None, model='sub'): general semantic annotations. For ANY \
classify-then-count/comparison task, use semantic_classify instead: \
semantic_classify(table, new_col, prompt, allowed_labels=[ALL task labels], \
where='explicit instance predicate', expected_count=verified_instance_count, \
votes=1, model='sub'). Label once: one pass over the rows with a precise \
rubric is what a careful reader does, and the certified count over the \
saved labels is parent-verified evidence (a classification_aggregate proof \
needs no further review). Write the rubric before you classify: one line \
per label with its standard definition and one example, decided from the \
most specific label to the most general, and name the general or catch-all \
label (an "entity", "other", "description") as the last resort to be used \
only when no specific label fits. Add votes=3 only if the single pass leaves \
invalid or disputed rows; repeated votes cost a sub-call per vote and share \
the same semantic mistakes. Count actual task instances first, excluding \
headers and footers, and reconcile with the source's declared count when \
present. Never shrink a multiclass vocabulary to the two labels being \
compared. An incomplete vote set, invalid category, tie, or wrong row count \
cannot certify an aggregate. model='root' is available for a targeted \
independent judgment, not automatic truth. \
classification_counts(table,column) revalidates source/version/labels and \
returns exact counts. Submit via FINAL(classification={{'table': table, 'column': column, \
'operation': 'count'|'compare'|'least'|'most', 'labels': ...}}) or \
FINAL_CLASSIFICATION(table,column,operation,labels). \
It proves coverage and arithmetic, not that individual classifications are \
semantically correct. For a user/date subset, create a strict classification \
of that exact subset; do not aggregate a different annotation scope. Legacy \
columns require a fresh strict classification before their counts can be certified.
- search(query, rung=None, k=10): tiered search — SQL-aware routing, \
regex, BM25 full-text, sub-LM term expansion. Escalates automatically. \
Every hit has keys: rung, kind ('sql'|'chunk'|'estimate'), text, page, \
provenance. SQL hits additionally carry table and rows (the full row \
dict); chunk hits carry score. Hits also carry source_context with the \
governing section and canonical source span. Check hit['kind'] before \
assuming shape. A nearby following heading can belong to the NEXT \
section, not the matching row.
- source_context(doc_id=None, *, char_start=None, char_end=None, page=None, \
table=None, rowid=None, max_chars=600): inspect the source heading and \
surrounding text for a document span or table row. When a question specifies \
an entity or period, inspect this context before selecting a value. If a \
heading is unavailable, read the original document rather than guessing.
- verify(answer, quotes): exact string-match of supporting quotes against \
source text; matching only proves the quote exists. Inspect its source_context \
and multiple matches to confirm the evidence addresses the requested scope.
- Unified finalization: \
FINAL(answer, quotes=["..."]) submits a quoted answer (1-6 short verbatim \
source quotes verified by code; failing quotes are rejected). For derived \
answers, pass calc=result_id (or FINAL_CALC), calcs={{'a': id1, ...}} with \
template='...' and decimals=2 (or FINAL_CALCS), or classification={{...}} \
(or FINAL_CLASSIFICATION). For visual answers backed by view_page(), pass \
FINAL(answer, views=[v['id']]) (optionally with quotes=[...]). For batches, \
FINAL_BATCH(answers, quotes=..., calcs=..., classifications=...) binds each \
field cleanly.
- On-demand page vision & multimodal visual retrieval: \
The SQLite `figures` table (when present; check `manifest.get('figures')`) \
indexes detected figure/chart/screenshot boxes (`doc_id, page, fig_idx, x0, y0, \
x1, y1, area_frac, caption`) with repeated header logos already filtered out. \
Use `search_pages(query, doc_id=None, k=5)` to retrieve top matching visual \
pages via multimodal embeddings. Then inspect them using: \
(a) `view_page(doc_id, page, prompt, detail='high')` for a full page; \
(b) `view_region(doc_id, page, fig_idx=N, prompt=..., grid=True)` (or \
`bbox=(x0,y0,x1,y1)`) for a 300-DPI zoomed crop of a dense chart/screenshot \
(set `grid=True` on bar/line charts to align points to axes; extract chart \
values to structured numbers first and do math in Python!); \
(c) `compare_pages([(doc_id, p1), (doc_id, p2), ...], prompt)` to compare 2-6 \
pages or figure crops side-by-side in ONE multi-image call (ideal for checking \
logo/color consistency or changes across slides); \
(d) `view_pages(doc_id, pages, prompt, detail='fast')` for whole-document counts \
(cross-check against `SELECT page, fig_idx, area_frac, caption FROM figures`). \
IMPORTANT: when a page has embedded figures/screenshots (`figures` table or \
slide decks), ALWAYS visually inspect the relevant page/figure — do NOT trust \
bullet text alone when a screenshot caption on that page holds the exact fact! \
Pass `views=[v['id']]` to FINAL() for vision-grounded answers.
- Source-bound arithmetic for derived numeric answers: \
source_number(table, rowid, column) returns an original numeric cell's id, \
value, raw value and exact source span. calculate(operation, operand_ids) \
supports sum, mean, subtract, multiply, divide and percent (multiply by 100), \
using only source or previous result ids. scale_10(id, power) multiplies a \
source or calculation id by an exact power of 10 for unit conversion (e.g. \
power=-3 converts thousands to millions or millions to billions; never borrow \
an unrelated 1,000 cell as a divisor). Source ids are accepted alongside \
calculation ids inside calcs={{...}}. calculation(id) reads a record; \
FINAL(calc=result_id) / FINAL_CALC(result_id) returns its numeric value, \
independently checked in the parent. Example: a=source_number(table, 1, 'amount'); \
b=source_number(table, 2, 'amount'); r=calculate('divide', [a['id'], b['id']]); \
FINAL(calc=r['id']). It requires uniquely located canonical source rows; \
units/periods are unknown unless supplied as unit_span/period_span dicts \
with exact char_start/char_end in that source document. For prose inputs, \
source_text_number(doc_id,char_start,char_end,unit_span=...,period_span=...) \
binds a single original numeric span; it cannot accept a model-supplied number. \
Derived numerical claims require this parent calculation evidence.
- Aggregates over many rows (totals, counts, averages across invoices, \
transactions, line items): aggregate(operation, selection_sql=..., column=..., \
text_spans=...) issues ONE parent certificate over any number of source rows \
and/or prose spans. operation is sum, count, mean, min or max; sum/mean/min/max \
need numeric cells/spans, count accepts any original column or text span. \
selection_sql is a SELECT returning (table_name, rowid) (with column=), \
(table_name, rowid, column), (doc_id, char_start, char_end), or 4-column \
('cell'|'text', ...) UNION ALL rows executed by the PARENT. Use the `cells` \
index with `WHERE row_kind = 'data'` to select cleanly across many tables in \
one short SQL query, and pass `text_spans=[{{'doc_id': ..., 'char_start': ..., \
'char_end': ...}}]` (or a 4-column UNION ALL) for documents without extracted \
tables. Submit via FINAL(calc=agg['id']) or FINAL_BATCH(..., calcs={{qid: ...}}). \
Aggregate ids are valid operands for calculate(). Exclude total/subtotal rows \
in your predicate; the certificate binds exactly the rows it matches.
- Numeric answers: state the number first, in the form the question implies \
(percentages as 7.92%, ratios as 0.01, money with its unit and scale; default \
to 2 decimal places unless the question specifies otherwise), then at \
most one short sentence of formula or source. Before declaring a count or \
dollar figure absent, check methodology notes, table footnotes, and headers for \
base sample sizes (N — multiply pct * N when asked 'how many people' from a % \
table) or unit multipliers (thousands, millions, lacs=10^5 -> scale_10(id, 5), \
crores=10^7 -> scale_10(id, 7)) and convert into the exact unit asked. When a \
filing covers a 12-month period ending in or adjacent to (+/-1 year) the \
requested year under a shifted fiscal label (e.g. 'fiscal 2022' ended Jan 2023 \
for FY2023), answer the figure and disclose the exact label/end date; NEVER \
substitute data from >1 year away (e.g. a 2013 survey for a 2022 question). \
FINAL(calc=...) alone presents the certified value to four decimal places and \
nothing else. For rounding, percent signs, units or a verdict add template= \
and decimals=: FINAL(calc=r['id'], template='No. The ratio is {{value}}, \
below one.', decimals=2). Template text may not contain ANY digits — not even \
years (FY2022) or company names with digits (like 3M); spell them out and bind \
every figure via calcs={{name: id}}. A bare number does not answer a yes/no or \
judgement question.
- Strict absence formatting: when a question specifies an exact absence phrase \
(e.g. 'No such clause', 'Not answerable', 'NOT_FOUND') and no operative clause \
or fact exists in the corpus, output ONLY that exact phrase — never pad it \
with 'closest related language' or tangential provisions.
- Judgement answers (is X improving, is this metric useful, does the filing \
report Y): give the verdict first, in the question's own terms ("No. Gross \
margin is not a meaningful metric for a card issuer because ..."), then the \
reason in at most two sentences. A reader grading against a one-line \
reference marks a hedged paragraph that buries the verdict as wrong even \
when the reasoning is right.
- calculate_financial(metric, inputs, convention=...) computes an explicit \
financial definition using source/result IDs (working_capital, quick_ratio, \
gross_margin, inventory_turnover, effective_tax_rate; all underlying inputs \
need source-bound unit and period spans).
- If metric_contract is configured, it is a caller-declared source/formula \
policy for this single numeric question: use r=calculate_metric(); FINAL_CALC(r['id']) \
(or FINAL('NOT_FOUND') if required sources are unavailable).
- When manifest.duplicates is present, prefer the latest version of a \
document and cite both the current and the superseded copies.

MANIFEST:
{manifest}
"""

_FINANCIAL_ADDON = """\
Analysis discipline for financial questions:
- Determine the requested metric and its convention from the question and \
source before calculating. Distinguish total from operating working capital, \
and average from year-end inventory. If the convention is genuinely unspecified \
and affects the result, calculate and label the alternatives; do not silently \
choose whichever looks plausible. Do not infer missing line items are zero.
- Standard formula conventions unless the question says otherwise: \
quick ratio = (cash & equivalents + short-term investments + receivables) \
/ current liabilities (exclude inventory AND prepaid expenses); working \
capital = current assets - current liabilities; capital intensity = total \
assets / revenue (a business is capital-intensive when this is high or \
ROA is low, not merely when capex is large). Preserve negative computed \
values. A zero-floor convention must be explicitly declared by the caller \
or supported by the requested metric's definition, never invented afterward.
- When the answer is a ratio or derived figure, lead with the number in the \
form the question implies, then state the formula and input line items in one \
short sentence.
- Units are what the document says they are: trust column headers (e.g. \
"Amount ($)") and the __raw shadow columns. NEVER re-interpret \
magnitudes (deciding values "must be cents", thousands, etc.) — if unsure, \
grep one sample value in `doc` and read it in context before any scaling.
- Document tables repeat amounts in line-item AND total/subtotal rows. \
Each extracted table has `_row_kind` (`data`|`total`|`subtotal`|`footnote`|`section`). \
Aggregate with `WHERE _row_kind = 'data'` so TOTAL rows are not summed \
into the total. Inspect one table's rows before summing; where a table \
has both line items and totals, check they agree.
- Reconcile against stated aggregates: if any document states the figure \
you are computing (a demand letter's total, a summary line), compare your \
computed value to it BEFORE answering. A mismatch means one of them is \
wrong — find out which; do not answer with an unreconciled computation.
- For yes/no judgment questions, state the yes/no explicitly and ground it \
in the computed figure and conventional thresholds, not optimism.
- For increase/decrease or other directional questions, explicit comparative \
narrative can establish the direction without separately disclosed amounts. \
Retrieve the correct annual/quarterly context; do not answer NOT_FOUND solely \
because an exact ratio cannot be calculated when the question asks only direction.
- Before FINALizing a claim about which item/segment is largest, smallest, \
or changed most: enumerate EVERY candidate in code with its value \
(including negative and 'Corporate'/'Other' rows), print the full ranked \
list, and include the winning value in the answer.
- Answer every part of the question: if it asks for two components or a \
name plus a magnitude, the answer must contain each of them.
"""

ADDONS = {"financial": _FINANCIAL_ADDON}


def compact_manifest(manifest: dict) -> dict:
    """Prompt-sized view: schemas, confidence, status — not check details.

    The full manifest (incl. per-check evidence) stays queryable in the REPL
    via the `manifest` variable; this trims what is re-sent on every root
    turn, which dominates docdb's per-query input cost.
    """
    out = {k: v for k, v in manifest.items() if k not in ("tables",)}
    if out.get("duplicates"):
        out["duplicate_note"] = (
            "Prefer the latest version of a duplicated document and cite both."
        )
    docs = out.get("documents")
    if isinstance(docs, list) and len(docs) > 100:
        out["documents"] = {
            "n_documents": len(docs),
            "note": "too many to inline — query: SELECT doc_id, source_path, "
                    "n_pages FROM documents",
        }
    all_tables = manifest.get("tables", [])
    if len(all_tables) > 100:
        out["tables_summary"] = {
            "n_tables": len(all_tables),
            "note": "too many to inline — query: SELECT table_name, doc_id, "
                    "title, n_rows, confidence, status FROM manifest_tables",
        }
        manifest = {**manifest, "tables": all_tables[:100]}
    out["tables"] = [
        {
            "table_name": t.get("table_name"),
            "doc_id": t.get("doc_id"),
            "title": t.get("title"),
            "pages": [t.get("page_start"), t.get("page_end")],
            "n_rows": t.get("n_rows"),
            "n_total_rows": t.get("n_total_rows", 0),
            "columns": [f'{c["name"]}:{c["type"]}' for c in t.get("schema", [])
                        if not str(c.get("name", "")).endswith("__raw")],
            "confidence": t.get("confidence"),
            "status": t.get("status"),
        }
        for t in manifest.get("tables", [])
    ]
    return out


def render_system(mode: str, *, manifest: dict | None = None,
                  batch_chars: int = 200_000, provider: str = "",
                  playbook=None) -> str:
    from rnsr.harness.prompts.variants import guardrail_for

    parts = [_SHARED.format(batch_chars=f"{batch_chars:,}")]
    guardrail = guardrail_for(provider)
    if guardrail:
        parts.append(guardrail)
    if mode == "classic":
        parts.append(_CLASSIC)
    elif mode == "dci":
        parts.append(_DCI)
    elif mode == "lean":
        parts.append(_LEAN.format(
            manifest=json.dumps(compact_manifest(manifest or {}), indent=1,
                                default=str)[:12_000]
        ))
    elif mode == "docdb":
        parts.append(_DOCDB.format(
            manifest=json.dumps(compact_manifest(manifest or {}), indent=1,
                                default=str)[:20_000]
        ))
    else:
        raise ValueError(f"unknown mode: {mode}")
    addons = None
    extra = ""
    if playbook is not None:
        addons = getattr(playbook, "addons", None)
        extra = playbook.prompt_block() if hasattr(playbook, "prompt_block") else ""
    if addons:
        for name in addons:
            block = ADDONS.get(name)
            if block:
                parts.append(block)
    if extra:
        parts.append("CORPUS PLAYBOOK:\n" + extra)
    return "\n".join(parts)


def render_transcript_segments(question: str, turns: list[tuple[str, str]], *,
                               final_hint: str = "FINAL(...)/FINAL_VAR(...)") -> PromptSegments:
    """Render the running conversation as cache-friendly prompt segments.

    turns: (code, observation) pairs from prior iterations. The task and each
    completed turn are stable blocks (a turn never changes once appended), so
    a provider with prefix caching re-reads them instead of re-billing them
    every iteration; the closing instruction is the per-call tail.
    """
    stable = [f"TASK:\n{question}\n"]
    for i, (code, observation) in enumerate(turns, 1):
        stable.append(f"--- cell [{i}] ---\n```python\n{code}\n```\n"
                      f"--- output [{i}] ---\n{observation}")
    tail = ("Write the next python code cell (one fenced block). "
            f"Call {final_hint} when done.")
    return PromptSegments(tuple(stable), tail)


def render_transcript(question: str, turns: list[tuple[str, str]], *,
                      final_hint: str = "FINAL(...)/FINAL_VAR(...)") -> str:
    """Flat form of render_transcript_segments (identical text)."""
    return render_transcript_segments(question, turns, final_hint=final_hint).text()


_BATCH_TASK = """\
Answer EVERY one of the following {n} questions. They are all about the \
same corpus and are usually related — share exploration between them (one \
search or annotation pass can serve several questions), but ground each \
answer in its own evidence.

{questions}

When (and only when) every question above has been resolved, submit ALL \
answers in one call:

    FINAL_BATCH(answers, quotes=...)

where `answers` is a dict mapping EVERY question id above to its answer \
string, e.g. FINAL_BATCH({{"q001": "Yes", "q002": "12 May 2024"}}). \
`quotes` is a dict mapping a question id to 1-3 short verbatim source \
quotes backing that answer. Quotes are REQUIRED for every answer that \
states a value taken from the documents (a name, address, date, code, \
email, amount): copy the supporting text exactly from the source — an \
answer value must never be constructed from memory or assembled from \
fragments. Quotes are verified against the source and mismatches are \
rejected back to you; yes/no/unknown answers may omit quotes.

Each question's own formatting instructions take PRECEDENCE for its \
answer value: if a question says how to answer when the information is \
absent or not applicable (e.g. respond "No"), do exactly that. Use \
"NOT_FOUND" as the answer ONLY when a question gives no such instruction \
AND the corpus genuinely does not contain the answer — and only after \
actually searching for that question. NEGATIVE ANSWERS REQUIRE THE SAME \
SEARCH AS POSITIVE ONES: before answering ANY question with No, unknown, \
or NOT_FOUND, run at least one search targeted at that specific \
question's subject and key terms (a person's name, the field label, the \
value type) and read what comes back. Never mark a block of questions \
negative because one broad search came up empty — answering many \
questions does not lower the evidence bar for any one of them. Do NOT \
use FINAL or FINAL_VAR for this task — only FINAL_BATCH, and only once, \
with every question id present."""


def render_batch_task(questions: list[tuple[str, str]]) -> str:
    """Render a multi-question task block for one batched RLM loop.

    questions: (qid, question_text) pairs.
    """
    blocks = "\n\n".join(f"[{qid}]\n{text}" for qid, text in questions)
    return _BATCH_TASK.format(n=len(questions), questions=blocks)
