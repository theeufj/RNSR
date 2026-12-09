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

| Benchmark | Raw files (`dci-raw`) | Whole doc | Classic (ingested REPL) | DocDB | Notes |
|---|---:|---:|---:|---:|---|
| **CUAD-long** (80 qs, 4 contracts ≥200k chars) | – | – | 50 / 80 (62.5%) | **62 / 80 (77.5%)** | Beats Classic by **+15.0 pts** ($p = 0.0042$ exact McNemar; `extraction` 33/40, `absent-clause` 29/40) and cuts silent false positives in half (20/40 → **10/40**). |
| **MMLongBench-Doc** (60 qs, 6 real long PDFs) | 25 / 60 (41.7%) | – | 35 / 60 (58.3%) | **41 / 60 (68.3%)** | Two-stage parallel `view_pages` + high-DPI zoom: beats raw PDFs by **+26.7 pts** ($p = 0.0009$), Classic by **+10.0 pts** ($p = 0.070$), and DocDB v1 by **+13.3 pts** ($p = 0.0215$). |
| **FinanceBench** (113 real SEC filings; 101 clean subset) | – | 87 / 113 (90 / 101) | **91 / 113** (94 / 101) | 90 / 113 (92 / 101) | Ties Classic ($p = 1.00$; 93/113 vs 94/113 under 6-entry rounding overlay; 0 genuine factual errors on clean 101). |
| **Dense hetero matter** (38 qs, 565 docs, 34 scans) | 30 / 38 (78.9%) | 24 / 38 (63.2%) | 37 / 38 (97.4%) | **38 / 38 (100%)** | Beyond-window stuffing drops to 24/38; raw files miss 7 scanned-invoice totals. |
| **Poisoned-matter / hard** (40 qs, 5 scenarios up to ~120k chars) | – | – | **40 / 40** | **40 / 40** | Both catch every decoy/conflict/missing-doc/table trap; DocDB adds 0 `low` false alarms (28 high, 12 medium). |

Key takeaways:

1. **DocDB beats a plain REPL on hard legal and multimodal PDF benchmarks.**
   On **CUAD-long** (200k–300k char SEC contracts), legal falsification rubrics
   plus strict no-hedging absence enforcement raised DocDB from 51/80 to
   **62/80 (77.5%)**, beating Classic by **+15.0 pts** ($p = 0.0042$) and
   cutting silent false positives in half (20/40 → 10/40). On
   **MMLongBench-Doc** (real long multimodal PDFs), layout-aware ingestion plus
   two-stage parallel `view_pages` / high-DPI `view_page` raised DocDB from
   33/60 to **41/60 (68.3%)**, beating raw PDFs by **+26.7 pts** ($p = 0.0009$)
   and Classic by **+10.0 pts** ($p = 0.070$).
2. **On clean single SEC filings, DocDB ties Classic while adding full
   auditability.** Across FinanceBench, DocDB ties Classic within noise
   (93/113 vs 94/113 under the 6-entry rounding overlay, $p = 1.00$; zero
   genuine factual errors on the 101 clean questions) while producing
   parent-verified citations (112/113) and replayable arithmetic/unit-scaling
   certificates (`calculate`, `aggregate`, `scale_10`). Offending-token template
   diagnostics cut template retry rejections in half (103 → 50), reducing cost
   and latency by ~12–18%. See [public subset](docs/benchmarks/public-2026-10.md),
   [provisional full runs](docs/benchmarks/public-full-2026-10.md), and
   [matter benchmarks](docs/benchmarks/matters-2026-10.md).
3. **Remaining limits.** (a) Dense multi-panel charts/screenshots on
   MMLongBench-Doc `visual` still leave headroom (6/15); (b) DocDB costs
   roughly 2–3× Classic (`$8.22` vs `$4.16` on CUAD-long, `$4.22` vs `$1.38`
   on MMLongBench-Doc, `$9.67–$11.02` vs `$2.74` on FinanceBench); (c) on
   CUAD-long, `low`-tier calibration still does not separate below signed-off
   ($p = 0.50$).

Because paying 2–3× on plain within-window lookups buys no extra accuracy,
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
column/unit headers and same-page parent headings into claim review. For
charts, figures, logos, and visual layouts on PDFs, `view_page(doc_id, page,
prompt)` renders the page outside the sandbox, calls the configured vision
model, and returns parent-owned handles anchored by `png_sha256` for
`FINAL(..., views=[...])`. Source-bound arithmetic (`source_number`,
`source_text_number`, `calculate`, `scale_10`, `aggregate` over table rows
and/or prose spans) and classification counts (`semantic_classify` +
`annotation_version` pinning) are independently recomputed by the parent.

A trust tier (`high` / `medium` / `low`) is a rule-derived review signal, not a
calibrated probability of correctness. On FinanceBench, `low` reliably flags
elevated miss risk (signed-off 84% vs `low` 44%, $p = 0.013$); on
MMLongBench-Doc (`auto` routing), signed-off reaches 70% vs `low` 40%
($p = 0.14$). On CUAD-long, corpus-wide absence probing eliminated the earlier
tier inversion (signed-off 66.7% vs `low` 78.6%, $p = 0.53$). See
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
