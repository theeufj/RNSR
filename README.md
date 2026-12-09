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
| **FinanceBench** (113 real SEC filings; 101 clean subset) | – | 87 / 113 (90 / 101) | **91 / 113** (94 / 101) | 88 / 113 (91 / 101) | Ties Classic ($p = 0.45$); DocDB `low` tier separates wrong answers (44% vs 84%, $p = 0.013$; 50% vs 94% clean, $p = 0.003$). |
| **MMLongBench-Doc** (60 qs, 6 real long PDFs) | 25 / 60 | – | **35 / 60** | 33 / 60 | RNSR ingest beats raw PDFs by **+13 to +17 pts** ($p \le 0.039$); DocDB cuts silent false accepts on unanswerables to 1/15 (vs 3/15). Both miss chart/figure `visual` qs (2–3/15). |
| **CUAD-long** (80 qs, 4 contracts ≥200k chars) | – | – | 50 / 80 | **51 / 80** | Ties Classic ($p = 1.00$); both have ~45–50% false positives on absent clauses. Trust tiers **invert** here (`low` 89.5% vs signed-off 55.7%, $p = 0.007$) because valid abstentions carry no quotes. |
| **Dense hetero matter** (38 qs, 565 docs, 34 scans) | 30 / 38 | 24 / 38 | 37 / 38 | **38 / 38** | Beyond-window stuffing drops to 24/38; raw files miss 7 scanned-invoice totals. |
| **Poisoned-matter** (40 qs, 5 small PDF scenarios) | – | – | **40 / 40** | **40 / 40** | Saturated at small (~15k-char) corpus scale; both catch every decoy/conflict/missing-doc trap. |

Key takeaways:

1. **Layout-aware ingestion + scan transcription is the biggest accuracy win.**
   On both real PDFs (MMLongBench-Doc: +13 to +17 pts, $p \le 0.039$) and
   scanned multi-doc matters (dense hetero: 37–38/38 vs 30/38), RNSR's
   ingestion layer prevents silent omissions that raw text extraction misses.
2. **No top-line accuracy advantage over a plain REPL once both get clean
   ingested text.** Across FinanceBench, MMLongBench-Doc, CUAD-long, and dense
   matters, DocDB ties Classic within noise ($p \ge 0.45$) at roughly
   **1.6–3.2× the cost** and **1.5–2× the latency**. See
   [public subset](docs/benchmarks/public-2026-10.md),
   [provisional full runs](docs/benchmarks/public-full-2026-10.md), and
   [matter benchmarks](docs/benchmarks/matters-2026-10.md).
3. **DocDB's unique value is verifiable audit trails and risk flagging on
   numeric/factual QA.** DocDB alone produces parent-verified citations
   (112/113 on FinanceBench), replayable arithmetic/unit-scaling certificates
   (`calculate`, `aggregate`, `scale_10`), and a working `low`-tier warning on
   factual/numeric tasks (FinanceBench $p = 0.013$, MMLongBench-Doc 62% vs 33%,
   $p = 0.073$).
4. **Two known limits.** (a) Embedded charts/figures on digital PDFs are not
   visually inspected yet (2–3/15 on MMLongBench-Doc `visual`); (b) quote-based
   trust tiers invert on negative-existence legal tasks (CUAD-long) because
   valid abstentions have no quote while over-claimed clauses quote adjacent
   text.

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
column/unit headers and same-page parent headings into claim review.
Source-bound arithmetic (`source_number`, `source_text_number`, `calculate`,
`scale_10`, `aggregate` over table rows and/or prose spans) and classification
counts (`semantic_classify` + `annotation_version` pinning) are independently
recomputed by the parent.

A trust tier (`high` / `medium` / `low`) is a rule-derived review signal, not a
calibrated probability of correctness. On factual/numeric benchmarks
(FinanceBench: signed-off 84% vs `low` 44%, $p = 0.013$; MMLongBench-Doc:
signed-off 62% vs `low` 33%, $p = 0.073$), `low` flags elevated miss risk;
on negative-existence legal tasks (CUAD-long), quote-based tiers currently
invert because valid abstentions carry no quote. See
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
