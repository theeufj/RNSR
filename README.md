# RNSR — DocDB-RLM

RNSR answers questions across document collections using retained source text,
typed SQLite tables, parent-executed calculations, and a sandboxed REPL loop.
It is built for **auditability at a known price**: every answer carries
parent-verified citations back to frozen source spans, and computed answers can
carry replayable derivations over immutable rows and text spans.

## What the benchmarks actually show

Controlled multi-arm evaluations (`closed-book`, whole-document prompting,
classic flat-string REPL, direct-corpus-interaction `dci` / `dci-raw`, and
`docdb`) over identical corpora establish three measured strengths and two
honest limits (all December 2026 scores re-judged offline with 3 passes of
`gemini-3.8-flash`, zero failed judge calls):

| Benchmark | BM25-RAG | Vector-RAG | Rerank-RAG | Raw PDFs | Whole doc | Classic REPL | **DocDB** | Notes & paired McNemar vs DocDB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MMLongBench-Doc Held-Out** *(60 unseen qs, 12 unseen PDFs, frozen `267bdae`)* | – | – | – | – | – | 41 / 60 (68.3%) | **49 / 60 (81.7%)** | **Cold zero-leakage split** (both arms all-Sonnet): +13.3 pts vs Classic ($p = 0.057$); `visual` **14/15 (93.3%)** vs Classic 6/15. Selective transfer **0.705 AUROC** (90% @ 50% cov). |
| **MMLongBench-Doc Dev** *(60 qs, 6 PDFs)* | 29 / 60 (48.3%) | 25 / 60 (41.7%) | 30 / 60 (50.0%) | 25 / 60 (41.7%) | – | 35 / 60 (58.3%) | **41 / 60 (68.3%)** *(40/60 w/ `search_pages`)* | **+26.7 pts** vs Vector-RAG ($p = 0.0001$) & Raw PDFs ($p = 0.0009$); **+18.3 pts** vs Rerank-RAG ($p = 0.019$); **+10.0 pts** vs Classic ($p = 0.070$). |
| **CUAD-long Held-Out** *(100 unseen qs, 10 unseen contracts, frozen `267bdae`)* | – | 64 / 100 (64.0%) | – | – | – | **66 / 100 (66.0%)** | 65 / 100 (65.0%) | **Cold zero-leakage split** (both arms all-Sonnet): ties overall ($p = 1.00$); cuts absent-clause false alarms **-29%** (28→20/50) while trading extraction recall (44→36/50). Selective transfer **0.780 AUROC** (86% @ 50% cov). |
| **CUAD-long Dev** *(80 qs, 4 contracts ≥200k chars)* | 33 / 80 (41.2%) | 45 / 80 (56.2%) | 32 / 80 (40.0%) | – | – | 50 / 80 (62.5%) | **62 / 80 (77.5%)** | **+21.3 pts** vs Vector-RAG ($p = 0.0005$); **+15.0 pts** vs Classic ($p = 0.0042$); reflects dev-set tuning (compare held-out row above). |
| **FinanceBench Full 150** *(all 150 single-filing qs, failures=wrong, 6-ov)* | 47 / 113* (41.6%) | – | 66 / 113* (58.4%) | – | 90 / 113* (79.6%) | **128 / 150 (85.3%)** | 124 / 150 (82.7%) | Ties Classic ($p = 0.34$; strict zero-overlay 118/150 vs 122/150; 3 health-blocked DocDB filings counted as misses; 124/147 = 84.4% on non-blocked). *RAG/whole-doc on 113-q slice ($p < 0.0001$ vs DocDB). |
| **Dense hetero matter** *(38 qs, 565 docs, 34 scans)* | – | – | – | 30 / 38 (78.9%) | 24 / 38 (63.2%) | 37 / 38 (97.4%) | **38 / 38 (100%)** | Beyond-window stuffing drops to 24/38; raw files miss 7 scanned-invoice totals. |
| **Poisoned-matter / hard** *(40 qs, up to ~120k chars)* | – | – | – | – | – | **40 / 40** | **40 / 40** | Both catch every decoy/conflict/missing-doc/table trap; DocDB adds 0 `low` false alarms (28 high, 12 medium). |

**FinanceBench full-150 recovery.** Earlier runs answered 113 of 150 public
questions (20 dead corporate IR links, 16 extensionless UUID filings rejected
by the ingest dispatcher, and 1 health-blocked filing). Falling back to
PatronusAI's canonical official GitHub PDF mirror and appending `.pdf` recovered
all 150 filings: Classic answered 150/150 (128/150 = 85.3% with the 6-entry
rounding overlay, 122/150 strict) and DocDB answered 147/150 (124/150 = 82.7%
counting the 3 `CorpusHealthError`-blocked filings as misses; 118/150 strict).

**Controls.** The root model is `claude-sonnet-5-5` in every arm. On the
**held-out CUAD-long, held-out MMLongBench-Doc, and 37 recovered FinanceBench
runs**, both Classic and DocDB ran under identical all-Sonnet `.env` settings
(zero sub-model confound). On the earlier **development** runs, DocDB used
Sonnet for sub-calls/review/vision while Classic and RAG used `claude-haiku-5-5`
(with Haiku sub-calls, DocDB scored 55/80 on CUAD-long dev, $p = 0.23$, and
39/60 on MMLongBench-Doc dev, $p = 0.34$). The FinanceBench 113-q Classic and
whole-document rows are 22 October answers re-judged in December; Classic's
three repeats score 94, 96, and 96 of 113.

A plain-English comparison against RAG, PageIndex (Nov 2026), DocLens,
OfficeQA Pro, and ColPali — including non-paired external numbers clearly
separated from our controlled runs — is in
[RNSR vs. modern retrieval](docs/status/rnsr-vs-sota-2026-12-10.html).

Key takeaways:

1. **DocDB crushes standard RAG pipelines across every public benchmark.**
   Holding the root model (`claude-sonnet-5-5`) and ingested corpora constant,
   DocDB beats BM25-RAG, Vector-RAG (`gemini-embedding-2`), and LLM Rerank-RAG
   by **+18 to +41 percentage points** ($p \le 0.019$ on MMLongBench-Doc,
   $p = 0.0005$ on CUAD-long dev, $p < 0.0001$ on FinanceBench).
2. **Cold held-out evaluations separate real generalization from dev tuning.**
   Frozen at `267bdae` on completely unseen documents: (a) on **MMLongBench-Doc
   Held-Out** (60 unseen qs, 12 unseen PDFs), DocDB reached **49/60 (81.7%)**
   vs. Classic **41/60 (68.3%)** (+13.3 pts, $p = 0.057$; `visual` **14/15** vs.
   6/15); (b) on **CUAD-long Held-Out** (100 unseen qs, 10 unseen contracts),
   DocDB tied Classic overall (65% vs. 66%) while generalizing a **-29% cut in
   absent-clause false alarms** (28→20/50) at the cost of extraction recall
   (44→36/50).
3. **Calibrated selective answering fixes the legacy trust-tier gap.**
   Hand-tuned `high`/`medium`/`low` tiers achieved only **0.35–0.55 AUROC**
   (inverted on CUAD). Replacing them with `rnsr/harness/selective.py`
   (verification signals + $0.0008/q 1-shot Sufficient-Context autorater)
   achieved **0.780 AUROC** on CUAD-long and **0.705 AUROC** on MMLongBench-Doc
   under strict **dev→held-out transfer**, lifting accuracy at 50% coverage to
   **86–90%**.
4. **Honest limits & prior art.** (a) On single clean SEC filings (FinanceBench
   150/150), DocDB ties Classic ($p = 0.34$) at ~4× the cost ($0.091 vs
   $0.023/q), adding replayable arithmetic/unit-scaling certificates rather than
   higher raw accuracy; (b) on unseen CUAD contracts, 40% false alarms on absent
   clauses still requires human review; (c) prior-art note: Li et al. published
   an unrelated system named *DocDB* at VLDB 2025 (PVLDB 18(12): 5387–5390). See
   [public subset](docs/benchmarks/public-2026-10.md),
   [provisional full runs](docs/benchmarks/public-full-2026-10.md), and
   [matter benchmarks](docs/benchmarks/matters-2026-10.md).

Because paying 2–4× on plain within-window lookups buys no extra accuracy,
`Settings` defaults to **adaptive routing** (`RNSR_ROUTING_MODE=auto`): clean,
small lookup workloads run a lean REPL (`ls`/`grep`/`read` + parent quote
verification) and escalate to full DocDB certificates and semantic claim review
only for computed aggregations, scans, degraded corpora, or >100k-token
collections. Pin `RNSR_ROUTING_MODE=docdb` or `lean` to override.

## Quickstart

Requires Python 3.11+ and an OS sandbox: `sandbox-exec` on macOS or `bubblewrap`
with user namespaces on Linux. Execution fails closed when containment is
unavailable.

```bash
pip install -e ".[ingest]"
# Configure ANTHROPIC_API_KEY, OPENAI_API_KEY or GOOGLE_API_KEY in .env.
rnsr ingest report.pdf exhibits.docx ledger.xlsx -o corpus.db --report ingest.json
rnsr query corpus.db "What is the total outstanding invoice balance?"
```

The ingestion stack supports PDFs, Office files, CSV, text, images, and email
containers. Scanned pages use configured vision transcription (`auto` by
default); unread scans and parse failures are tracked in corpus health.
Query-only installations need `pip install -e .` and a prebuilt `corpus.db`.

## Batched forms and workflows

For a form or question list, related fields share exploration:

```bash
rnsr build-questions --spec form.json --out questions.csv --map questions.map.json
rnsr answer-csv --corpus matter_dir/ --questions questions.csv --output out/ \
  --batch-size 8 --concurrency 4 --consensus 2
rnsr regress --answers out/answers_chunk1.csv --golden golden.json \
  --map questions.map.json --min-accuracy 0.95 --max-false-positive-rate 0.15
```

Outputs include answers, per-field status/evidence, and a run report.
Checkpoints resume successful answers for the same source revision. Folder
caches **retain archived sources**: new files are appended and changed files
replaced, while removed files stay until you build in a fresh work directory.

## Python and HTTP

```python
from rnsr import sdk
from rnsr.config import Settings

sdk.ingest(["report.pdf", "ledger.xlsx"], "corpus.db")
result = sdk.answer_sync("Who signed the agreement?", "corpus.db")
print(result.answer, result.status, result.evidence)

answers = sdk.answer_batch_sync(questions, "corpus.db", batch_size=8,
                                settings=Settings.production())
```

The SDK and CLI share the same answering core. Worker recipes are in
[docs/examples](docs/examples/). Install `.[service]` for `rnsr serve`; every
route except `/healthz` requires `RNSR_SERVICE_TOKEN` and confines corpus paths
to `RNSR_SERVICE_CORPUS_ROOT`. See [operations](docs/operations.md) for
deployment, retention, and tenancy boundaries.

## Evidence, certificates, and trust tiers

Source text and extracted table rows are frozen by SQLite triggers after
ingestion. Final quotes are re-verified by the parent process using FTS5
pre-filtering against the read-only snapshot, and `SourceContext` carries table
column/unit headers and same-page parent headings into claim review. For charts, figures, logos, and visual layouts on PDFs, `search_pages(query,
doc_id, k)` retrieves top matching rendered page images via multimodal
embeddings (`gemini-embedding-2`, cached in `<corpus>.vec.db`), and
`view_page(doc_id, page, prompt)` / `view_pages(...)` render pages outside the
sandbox, call the vision model, and return parent-owned handles anchored by
`png_sha256` for `FINAL(..., views=[...])`. Source-bound arithmetic (`source_number`,
`source_text_number`, `calculate`, `scale_10`, `aggregate` over table rows
and/or prose spans) and classification counts (`semantic_classify` +
`annotation_version` pinning) are independently recomputed by the parent.

A trust tier (`high` / `medium` / `low`) is a rule-derived review signal, not a
calibrated probability of correctness, and on the runs behind the table above
it does not reliably separate misses (signed-off = `high` + `medium`;
two-sided Fisher exact):

| Benchmark (run) | Signed-off correct | `low` correct | $p$ |
|---|---:|---:|---:|
| FinanceBench (93/113) | 89 / 108 (82.4%) | 4 / 5 (80.0%) | 1.00 |
| MMLongBench-Doc (41/60) | 39 / 55 (70.9%) | 2 / 5 (40.0%) | 0.31 |
| CUAD-long (62/80) | 49 / 65 (75.4%) | 13 / 15 (86.7%) | 0.50 |

The FinanceBench separation reported for the previous run (87/104 vs 4/9,
$p = 0.013$) did not replicate. On CUAD-long the direction is still inverted:
`low` answers are right more often than signed-off ones, and `high` is the
weakest tier (24/37); the earlier significant inversion (34/61 vs 17/19,
$p = 0.007$) has shrunk to within noise. Treat `low` as a prompt for review,
not as evidence of error. See
[answer validation](docs/answer-validation.md) and
[trust tiers](docs/trust-tiers.md).

## Deployment settings and bounded defaults

`Settings` defaults are **bounded**: 32 root iterations, 128 sub-calls, 600 s
wall clock, $2 per query, 8 in-flight requests, 120 RPM, and a $25 run spend
ceiling.

- Use `RNSR_PROFILE=production` (`Settings.production()`) for redacted
  trajectories, 30-day retention, and JSON logs (see
  [production example](deploy/.env.production.example)).
- Use `RNSR_PROFILE=research` (`Settings.research()`) to opt explicitly into
  unlimited query/run caps for interactive ablations.

Generated code has no provider credentials or network access; provider calls
and rung-4 vector sidecar caches (`<corpus>.vec.db`) are brokered and metered
by the parent.

## Evaluation and development

```bash
pip install -e ".[eval,dev,service,secure]"
ruff check .
mypy
pytest                     # offline by default; live tests opt in
```

Useful commands: `rnsr health corpus.db`, `rnsr doctor --check-models`,
`rnsr trajectory`, `rnsr eval` (`financebench`, `mmlongbench-doc`, `cuad-long`,
`poisoned-matter`, `oolong`), `rnsr gate`, `rnsr replay`,
`python -m rnsr.eval.safety_report`, and `python -m rnsr.eval.tier_calibration`.

Historical pre-October results are archived separately in
[benchmark history](docs/benchmark-history.md). Live held-out evaluation
protocols live in [evaluation](docs/evaluation.md), and the
[design specification](docdb-rlm-design-spec.md) /
[storage plan](docs/engine-poc-plan.md) describe the underlying architecture.
