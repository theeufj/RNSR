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

_DOCDB = """\
The corpus is preloaded as a typed environment:
- `db`: sqlite3 connection. Extracted document tables (schemas below) are \
queryable with exact SQL. Source rows are immutable; you may add \
annotation columns via the semantic_annotate tool.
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
only when no specific label fits. Measured: a rubric that let the generic \
label absorb places, people and abstract concepts labelled 93% of lines \
right and almost no count exactly right, because every exact count needs \
every line right. Add votes=3 only if the single pass leaves \
invalid or disputed rows; repeated votes cost a sub-call per vote and share \
the same semantic mistakes. Count actual task instances first, excluding \
headers and footers, and reconcile with the source's declared count when \
present. Never shrink a multiclass vocabulary to the two labels being \
compared. An incomplete vote set, invalid category, tie, or wrong row count \
cannot certify an aggregate. model='root' is available for a targeted \
independent judgment, not automatic truth. \
classification_counts(table,column) revalidates source/version/labels and \
returns exact counts. FINAL_CLASSIFICATION(table,column,'count',[label]), \
'compare',[left,right], or 'least'/'most' with no labels computes the final \
answer in the parent, including ALL tied labels. It proves coverage and \
arithmetic, not that individual classifications are semantically correct. \
For a user/date subset, create a strict classification of that exact subset; \
do not aggregate a different annotation scope. Legacy columns require a \
fresh strict classification before their counts can be certified.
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
- In this environment FINAL takes quotes: FINAL(answer, quotes=["..."]) — \
1-3 short verbatim source quotes backing the answer, verified by code; a \
FINAL with failing quotes is rejected back to you. Copy quote text exactly \
from search hits or doc. Computed values (SQL aggregates, ratios) also \
need source evidence: use FINAL_VAR(variable, quotes=["source excerpt"]).
- Source-bound arithmetic for derived numeric answers: \
source_number(table, rowid, column) returns an original numeric cell's id, \
value, raw value and exact source span. calculate(operation, operand_ids) \
supports sum, mean, subtract, multiply, divide and percent (multiply by 100), \
using only source or previous result ids. calculation(id) reads a record; \
FINAL_CALC(result_id) returns its numeric value, independently checked in \
the parent. Example: a=source_number(table, 1, 'amount'); \
b=source_number(table, 2, 'amount'); r=calculate('divide', [a['id'], b['id']]); \
FINAL_CALC(r['id']). It requires uniquely located canonical source rows; \
units/periods are unknown unless supplied as unit_span/period_span dicts \
with exact char_start/char_end in that source document. Those spans prove \
text occurrence, not compatible units, periods, or the correct formula. \
For prose inputs, source_text_number(doc_id,char_start,char_end,unit_span=..., \
period_span=...) binds a single original numeric span; it cannot accept a \
model-supplied number. Do not invent replacement operands. Derived numerical \
claims require this parent calculation evidence, even when the arithmetic \
looks simple. FINAL/FINAL_VAR are for directly supported textual answers; \
they do not certify a calculation's source-to-result derivation.
- Aggregates over many rows (totals, counts, averages across invoices, \
transactions, line items): aggregate(operation, selection_sql=..., column=...) \
issues ONE parent certificate over an exact set of source rows, with no cap \
on how many. operation is sum, count, mean, min or max; sum/mean/min/max \
need an original numeric column, count accepts any original column (an \
invoice number, a name) since it counts rows. Rows must belong to registered \
tables (manifest_tables), not `documents` or `cells` themselves; a document \
with no extracted table cannot be a row here, so for a count across such \
documents use source_number text spans plus calculate instead. selection_sql \
is a SELECT returning (table_name, rowid) (then give column=) or (table_name, \
rowid, column); the PARENT executes it on its read-only snapshot, so the \
predicate itself is part of the certificate and the reviewer judges the SQL, \
not your description. Build it over the source tables' own rowids, e.g. a \
UNION ALL over the relevant tables, or a query on `cells`/`manifest_tables` \
joined back to table rowids. Alternatively pass rows=[(table, rowid, column), \
...] you selected yourself with selection='why'; that is weaker evidence \
because the reviewer must take your word for the scope. The parent re-reads \
every row from the frozen tables and binds the set by digest. Submit with \
FINAL_CALC(agg['id']) for one answer, or in a batch with \
FINAL_BATCH(answers, quotes=..., calcs={{qid: agg['id'], ...}}): the parent \
resolves each calcs field itself and the field's answer becomes the \
certified value; to add words or rounding use calcs={{qid: {{'id': agg['id'], \
'template': 'Total ex GST ${{value}}', 'decimals': 2}}}} or {{'results': \
{{'a': id1, 'b': id2}}, 'template': '{{a}} of which {{b}} unpaid'}} (template \
text may not contain digits). A certificate certifies a number; for a label \
answer (which project, which month) answer in text with quotes, and give the \
supporting totals via a template if useful. Aggregate ids are \
valid operands for calculate (e.g. invoices minus credit notes minus \
remittances). Prefer this to summing in Python and quoting a few rows: a \
Python total is an unverified claim and a reviewer sees at most three quotes; \
a certificate is checkable evidence for any number of rows. Exclude \
total/subtotal rows in your predicate; the certificate binds exactly the rows \
it matches.
- Numeric answers: state the number first, in the form the question implies \
(percentages as 7.9%, ratios as 0.01, money with its unit and scale), then at \
most one short sentence of formula or source. FINAL_CALC presents a certified \
value to four decimal places; for rounding, percent signs or units use \
FINAL_CALCS or a FINAL_BATCH calcs template with decimals=. A bare \
50-digit quotient, or a paragraph that states the method before the number, \
is a wrong answer to the reader even when the arithmetic is right.
- Judgement answers (is X improving, is this metric useful, does the filing \
report Y): give the verdict first, in the question's own terms ("No. Gross \
margin is not a meaningful metric for a card issuer because ..."), then the \
reason in at most two sentences. A reader grading against a one-line \
reference marks a hedged paragraph that buries the verdict as wrong even \
when the reasoning is right.
- FINAL_CALCS('The prior ratio was {{prior}} and the current ratio is {{current}}.', \
{{'prior': prior_result_id, 'current': current_result_id}}, decimals=2) renders \
multiple parent-owned calculations into an answer. The template cannot contain \
numeric literals, attribute lookups or format expressions; use named placeholders. \
Rounding is applied by the parent and raw values remain in the evidence. \
Source units, periods, input roles and formulas accompany the answer for review.
- calculate_financial(metric, inputs, convention=...) computes an explicit \
financial definition using source/result IDs. Supported roles: working_capital \
with total (current_assets,current_liabilities) or operating \
(operating_current_assets,operating_current_liabilities); quick_ratio with \
liquid_assets (cash,short_term_investments,receivables,current_liabilities) or \
cash_receivables (cash,receivables,current_liabilities); gross_margin with \
gross_profit_over_revenue (gross_profit,revenue); inventory_turnover with \
year_end (cost_of_sales,ending_inventory) or average \
(cost_of_sales,beginning_inventory,ending_inventory); effective_tax_rate with \
tax_over_pretax_income (income_tax_expense,pretax_income). All underlying inputs \
need source-bound unit and period spans. State the chosen convention; source \
occurrence alone does not establish the correct economic definition.
- If metric_contract is configured, it is a caller-declared source/formula \
policy for this single numeric question. Inspect it, then use \
r=calculate_metric(); FINAL_CALC(r['id']). Its exact sources and formula \
are enforced by the parent; changing the displayed dict cannot change the \
policy. A missing formula or unavailable required source means \
FINAL('NOT_FOUND'). Other FINAL/FINAL_VAR answers and generic calculated \
results are rejected in this mode. The caller's declared financial \
convention is not itself proof that the source defines the requested metric. \
The coverage bridge preserves its raw ratio unless the caller explicitly \
sets nonpositive_numerator='zero'; that convention retains the raw numerator \
and ratio in the proof and requires a positive denominator.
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
- When the answer is a ratio or derived figure, your FINAL answer must \
state the formula and the input line items used — not just the number.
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
    elif playbook is None and mode == "docdb":
        addons = list(ADDONS)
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
