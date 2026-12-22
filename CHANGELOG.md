# Changelog

## 1.0.1 (2026-12-23)

- Include SciPy in the evaluation and development extras for selective answering.
- Include pdfplumber and pypdfium2 in the development extra for PDF tests.
- Simplify the PDF text filter to satisfy Ruff SIM102 while preserving blank-text handling.
- Update Paper #3 and the accompanying slides with held-out results and calibration analysis.

## 1.0.0 (2026-12-10)

Promoted `1.0.0rc1` to stable `1.0.0` following completion of full-150
FinanceBench recovery, cold held-out CUAD-long (100 unseen questions) and
MMLongBench-Doc (60 unseen questions) evaluations on frozen commit `267bdae`,
calibrated selective answering (`rnsr/harness/selective.py`), and Paper #3
(`docs/paper/rnsr-lessons-2026-12.{html,pdf,tex}`).

### Auditability, reliability, and adaptive routing overhaul (December 2026)

- **Bounded defaults & verified models.** `Settings` now defaults to bounded
  query/run caps (`max_root_iters=32`, `max_sub_calls=128`, `max_wall_s=600`,
  `max_spend_usd=2`, `max_in_flight_requests=8`, `max_requests_per_minute=120`,
  `run_spend_ceiling_usd=25`); `Settings.research()` / `RNSR_PROFILE=research`
  is the explicit opt-in for unlimited caps. `rnsr/llm/validate.py` `_matches`
  no longer accepts reverse-prefix typos (`gpt-5.6-tera` against `gpt-5`).
  `DEFAULT_MODELS` updated to verified Dec 2026 models (`claude-sonnet-5-5` /
  `claude-haiku-5-5`, `gpt-6.2-sol` / `gpt-6-luna` / `gpt-6.1-terra`,
  `gemini-3.8-flash` / `gemini-3.5-flash-lite`); `openai_client` strips
  sampling params on `gpt-6*` and meters cached prompt tokens alongside Gemini;
  `cost.py` models long-context tiered pricing (Haiku 5.5 >100k 5×, GPT-6 >272k
  2×/1.5×).
- **Scaling, concurrency, and drift fixes.** `Verifier` (`rnsr/env/verify.py`)
  pre-filters candidate docs via `fts_chunks` instead of normalizing the entire
  corpus twice per query. Rung-4 embeddings persist in a parent-owned
  `<corpus>.vec.db` sidecar (invalidating stale chunk digests / model swaps)
  and meter usage through `BudgetLedger` and `Governor`. `semantic_classify`
  defaults to `votes=1` in code (matching the prompt), pins explicit
  `annotation_version` handles through `classification_counts` /
  `FINAL_CLASSIFICATION`, and sets `PRAGMA busy_timeout=30000`.
  `lifecycle.append` / `replace_document` parse and transcribe outside
  `BEGIN IMMEDIATE` and accept `--llm` hooks from the CLI. Fixed HTTP audit
  allowlist (`certificate_nudge`, `claim_review_halted`) and trajectory replay
  pushback parity.
- **Offline trust-tier calibration & reachable certificates.** Added
  `rnsr.eval.tier_calibration` over existing `runs/` records (zero API spend).
  Redesigned `assign_tier()` to separate repaired mechanical nudges from
  per-field contested reviews, prevent unrelated corpus-level `untrusted_tables`
  warnings from downgrading clean answers, and bind table quality on exact
  row-line overlap rather than page co-occurrence. Added `row_kind` to `cells`
  (schema + migration), mixed table+prose span support in `aggregate()`
  (`text_spans=` and 4-column `UNION ALL` `selection_sql`, 32k char limit), and
  `table_groups()` header clustering.
- **Adaptive routing, simplified controller API, and maintainability.**
  Decomposed `RootRunner.run()` into `LoopState` + composable `AcceptanceGate`
  pipeline (`rnsr/harness/gates.py`) and `rnsr/harness/consensus.py`. Added
  `routing_mode="auto"` (`rnsr/harness/routing.py`) to route clean small
  lookups to a lean REPL (`ls`/`grep`/`read` + parent quote verify) with
  selective high-risk review escalation, unified `FINAL`/`FINAL_BATCH` APIs,
  exposed `ls`/`grep`/`read` in DocDB, made `_FINANCIAL_ADDON` opt-in via
  `Playbook`, moved CUAD/FinanceBench clause rubrics to `Playbook.review_rubrics`,
  merged `partb-scores` rubric improvements, added `rnsr.eval.datasets.real_scans`
  scan-authenticity loader, and added `mypy` to `dev` and CI.
- **Packaging & repo hygiene.** Added root MIT `LICENSE`, removed unreferenced
  `ground_truth_v0.1.3*.csv` from git and sdist, documented synthetic
  provenance in `testMatter/README.md`, published
  `docs/benchmarks/public-full-2026-10.md`, and aligned `README.md` with the
  auditability positioning.
- Fixed: a judge call that returned no verdict was scored as a vote for
  "wrong". The judge reply budget was 400 output tokens, which a reasoning
  model also spends on hidden reasoning, so `gemini-3.8-flash` was cut off
  before its verdict line on roughly one judged row in five; `rejudge` then
  counted the missing verdict as not-YES, and `rnsr eval` left the row
  `correct=False, scored_by="string"`. The 26 October judge-v4 totals on
  `runs/public-full` were deflated by this (10 to 19 rows per arm) and must
  not be quoted. Now: `JUDGE_MAX_TOKENS = 2000`; a failed call is retried
  once (`judge_verdict_with_usage`); `majority_verdict` needs a strict
  majority of the passes asked for and treats a failed call as no vote; a
  row no judge decided is `scored_by="judge_unavailable"`, counted in
  `rejudge_summary.json` (`judge_unavailable`, `accuracy_judged`, per-judge
  `failed_calls`/`undetermined_rows`), warned about on the command line and
  flagged in the cross-system report as making the totals lower bounds.
- Fixed: `FINAL(calc=...)` discarded any wording passed with it. The unified
  call returned the bare certified number and ignored `answer=`, `template=`
  and `decimals=`, while the prompt told the model to add `template=` and
  `decimals=` for rounding and units. On the 9 December FinanceBench DocDB
  run (`runs/public-dec`) all 33 single-calculation answers lost their
  sentence; yes/no and judgement questions were answered "1.5671" or
  "-1561" (3 of 11 such answers scored right, three of the misses were right
  in October). Now `FINAL(calc=id, template=..., decimals=...)` renders the
  template in the parent like `FINAL_CALCS`; `FINAL(calc=id, decimals=n)`
  rounds; answer text without a template, `calc=` with `calcs=`, and
  `template=`/`decimals=` without a certificate raise instead of being
  dropped. The prompt carries one worked example.
- Verification scope, unit scaling, and FinanceBench adjudication:
  - `SourceContext` (`rnsr/env/evidence.py`) now attaches `table_header` (top
    column/unit header lines of the enclosing table within the same section)
    and earlier same-page `page_headings` (e.g. a segment title above a
    subsection heading), forwarded into `claim_review` evidence so the
    reviewer can check column period, unit banner, and consolidated vs
    segment scope.
  - `extract_requirements` (`rnsr/harness/claim_requirements.py`, v3) no
    longer gates `requested_period_scope` behind contract/direction rubrics;
    it emits `requested_period_scope`, `requested_unit_and_scale`, and
    `requested_comparison_coverage` on general questions, enforced by
    `claim_review` (`claim-support-v5`); raised lexical `MAX_QUOTES_PER_FIELD`
    and `claim_review` quote limit from 3 to 6 so multi-segment comparisons
    can cite every compared alternative.
  - Added exact power-of-10 unit scaling `scale_10(id, power)`
    (`rnsr/env/calculations.py`, `sandbox.py`, `tools.py`, `claim_review.py`)
    so thousands/millions/billions conversions are parent-certified without
    arbitrary literal constants; `resolve_finals` now also accepts `src_`
    records inside `calcs={...}` alongside derived results.
  - `_headline_number` (`rnsr/harness/gates.py`) skips calendar dates,
    quarters, and filing/note references so `certificate_nudge` stops firing
    on non-numeric answers; `answer_form_gap` rejects raw pipe-delimited
    table rows and double-negative polarity wording (`decreased by -X`)
    before claim review.
  - Narrow `financebench_overlay.json` updated (`2026-12-09`) with three
    additional justification-backed rounding-in-gold equivalents (`04854`,
    `04171`, `05718`); added `financebench_adjudication.json` auditing the 13
    universal misses across all 12 reading runs and `--adjudication` in
    `rnsr.eval.public_arms_report` (reporting clean-subset totals alongside
    the primary raw totals).
- New safety, legal, and multimodal benchmarks (`rnsr eval`):
  - `poisoned-matter` (`rnsr/eval/datasets/poisoned_matter.py`): 40-question
    deterministic PDF suite across five scenarios (`clean_control`,
    `narrative_decoy`, `missing_evidence`, `conflicting_records`,
    `corrupted_table_trap` / `corrupted_table_incomplete`).
  - `mmlongbench-doc` (`rnsr/eval/datasets/mmlongbench.py`): HuggingFace
    `yubo2333/MMLongBench-Doc` loader with seeded `--stratify` balancing
    `table`, `text`, `visual`, and `unanswerable`.
  - `cuad-long` (`rnsr/eval/datasets/legal.py`): expanded `load_cuad` with
    `per_contract` and `balanced=True` (80 balanced `extraction` /
    `absent-clause` questions across the four >=200k-char contracts).
  - `rnsr.eval.safety_report`: cross-arm report measuring overall/per-class
    accuracy, silent false-acceptance rate on unanswerable/conflict items,
    and DocDB selective accuracy (`high`+`medium` vs `low`, Fisher exact p).
- Accuracy overhaul — Tracks 1–3 & 5:
  - **On-demand page vision (`view_page`):** parent-brokered
    `view_page(doc_id, page, prompt, dpi=150)` renders PDF/image pages via
    `pypdfium2` outside the sandbox, calls the configured vision model
    metered through `BudgetLedger`, returns parent-owned `view_N` handles
    anchored by `png_sha256`, and integrates with `FINAL(answer, views=...)`,
    `claim_review` (`page_vision` evidence), `AnswerEvidence` (no
    `zero_quotes` penalty), and `select_mode` visual routing.
  - **Legal falsification & absence tier-inversion fix:** expanded
    `DOMAIN_RUBRICS["contracts"]` (`task-requirements-v4`) with operational
    distinctions for `uncapped_liability`, `termination_for_convenience`,
    `third_party_beneficiary`, `ip_ownership_assignment`,
    `volume_restriction`, `post_termination_services`, and
    `operative_clause_existence`; `gates.py` uses `root_model` for legal
    clause-falsification review. Added `"not answerable"`, `"no such clause"`,
    and `"not determinable"` to `AnswerKind.ABSENT` (`rnsr/answer_semantics.py`)
    and passed `negative_audit` into `claim_review` (`claim-support-v6`) so
    corpus-wide zero-hit probes verify absence at `medium` tier instead of
    rejecting 3× and inverting `low` tier.
  - **Disclose-and-answer & unit synthesis:** updated `requested_period_scope`,
    `claim_review`, and prompt so shifted fiscal-year labels (e.g. "fiscal
    2022" ended Jan 2023 when asked for FY2023) report the value and disclose
    the filing's label rather than abstaining; added cross-section `N`/unit
    multiplier synthesis (`lacs`, `crores`, `thousands`, `millions`) and
    2-decimal default precision.
  - Added `poisoned-matter-hard` (`hard=True`, ~200k-char filler-padded binders).
- Two-stage parallel vision, strict absence/period bounds, and retry diagnostics:
  - Added parallel `view_pages(doc_id, pages, prompt, detail="fast")` (110 DPI,
    cheap fast sub-model triage across up to 24 pages in one call) paired with
    `view_page(..., detail="high")` (220 DPI, `root_model` zoom for dense
    charts, legends, and dropped multi-page table rows; 64-page session cap).
  - Tightened disclose-and-answer period matching to ±1 year fiscal-vs-calendar
    shifts only (forbidding multi-year substitutions such as a 2013 survey for
    a 2022 question); added Indian scale units (`lacs`/`crores`/`in rupees`)
    and `% × N` headcount conversion guidance.
  - Added hedged-absence detection in `answer_form_gap` and `claim_review`
    (rejecting answers that conclude no operative clause exists yet append
    "closest language for lawyer review"), escalated `contracts` clause-
    falsification queries to `"docdb"` in `select_mode` (`auto` routing), and
    named offending digit tokens (`3M`, `FY2022`) in `render_calculations`
    `ValueError` messages to cut wasted template-retry iterations.
- Multimodal page embeddings (`search_pages`) & sidecar-safe RAG baselines:
  - Added `GeminiClient.embed_images` (`rnsr/llm/gemini_client.py`) and
    `PageEmbeddingStore` (`rnsr/env/page_embeddings.py`), exposed as
    `search_pages(query, doc_id=None, k=5)` in the sandboxed REPL: lazily
    embeds rendered PDF page images via `gemini-embedding-2` into
    `<corpus>.vec.db` (cached once per PDF, thread-safe with `_PDFIUM_LOCK`),
    letting DocDB jump straight to chart/figure/diagram pages before high-DPI
    `view_page(..., detail="high")`.
  - Updated `vector-rag` (`rnsr/eval/baselines/rag.py`) to open `corpus.db`
    read-only and persist embeddings in the `<corpus>.vec.db` WAL sidecar
    under a per-corpus lock.
- Multi-panel visual upgrade (`figures` table, `view_region`, `compare_pages`):
  - Docling ingestion (`rnsr/ingest/parse.py`, `writer.py`, `db/schema.py`,
    `db/artifact.py`) now persists detected `PictureItem` bounding boxes into
    the SQLite `figures` table (normalized top-left `[0..1]`, automatically
    filtering repeated header/footer logos) and exposes per-page counts in
    `manifest['figures']`, `SourceContext['page_figures']`, and `claim_review`.
  - Added `view_region(doc_id, page, bbox=..., fig_idx=..., dpi=300, grid=True)`
    for high-DPI zoomed crops with optional 10×10 axis guide lines, and
    `compare_pages(items, prompt)` backed by native multi-image `vision_many`
    across Anthropic, Gemini, and OpenAI clients for direct side-by-side logo,
    color, and multi-panel comparison.
- Calibrated selective answering, full-150 FinanceBench recovery, and held-out splits:
  - Added `rnsr/harness/selective.py` and `rnsr/eval/selective_eval.py`:
    L2-regularized selective-answering head + optional 1-shot Sufficient-Context
    autorater evaluated via 5-fold out-of-fold AUROC, AURC, and
    accuracy@coverage curves (comparing directly against legacy trust tiers).
  - Updated `financebench.py` with PDFium readability verification and
    PatronusAI's canonical official GitHub PDF mirror fallback so all 150/150
    public FinanceBench filings load without dead IR links or corrupt PDFs.
  - Added strictly held-out evaluation splits (`cuad-long-heldout` over the 10
    untouched 100k–199k-char contracts; `mmlongbench-doc-heldout` excluding all
    6 dev PDFs), added `officeqa-pro` / `officeqa-pro-v2` loader
    (`rnsr/eval/datasets/officeqa.py`), and dialed back the aggressive
    `page_figures > 0` hard rejection rule in `claim_review.py`.

### Prior October 2026 changes (included in 1.0.0rc1)

- Benchmark instrument (`docs/benchmarks/public-full-2026-10.md`). `rnsr eval
  --repeat K` answers the same items K times into `<bench>-<system>-r<k>`;
  a `closed-book` arm (question only, no documents) measures how much of a
  public-benchmark score is recall; each result records `cap_hit`
  (spend/iterations/wall) and `judge_cost_usd`. `rnsr.eval.stats`: Wilson
  95% intervals, exact McNemar on discordant pairs, paired bootstrap on the
  accuracy difference, repeat ranges; `public_arms_report` shows them and
  ignores repeats cut short by an outage. `rnsr.eval.rejudge --judges
  provider:model,...` judges with more than one provider (default passes 3),
  requires every judge's majority to agree, marks disagreements
  `judge_disputed`, reports Cohen's kappa and judge spend, and always puts
  disputed rows in the adjudication file; `gemini-3.8-flash` verified and
  priced as the second judge. Judge v4 (`4-values-must-match`): a matching
  verdict word with a different value is NO, and a candidate that states two
  values without retracting one has not answered. `rnsr.eval.gold_overlay`
  and `datasets/financebench_overlay.json`: accepted equivalents for golds
  whose stated form disagrees with the dataset's own justification, each
  with a reason and source column; rows it accepts are
  `scored_by=gold_overlay` and reported with and without. FinanceBench items
  carry `question_type`/`question_reasoning`. `rnsr.eval.oolong_report`:
  accuracy by task type and context length, and for DocDB the per-line
  labels it saved joined to the dataset's gold labels (label accuracy,
  confusion, counts-vs-answer cross-tab). First finding from it: DocDB's
  labels were 93% right with the generic label absorbing places, people
  and concepts, so almost no exact count was right while relative-frequency
  questions survived.
- Review loop bounded and certificate-aware. `claim_review_certificate_policy`
  defaults to `skip`: a field whose proof is an aggregate certificate with a
  parent-executed selection is supported without a model review
  (`reason_code=certificate_parent_verified`); a certified classification
  count gets one scope-only round in which the reviewer may contradict only
  by naming a clause, row or missing category. `claim_review_max_rounds`
  defaults to 3 (review, adjudication, one resubmission; was 6); contested
  fields then surface as low tier instead of spending the root budget.
  `require_certificate_for_derived` (default on): a final whose headline
  quantity appears in no verified quotation and carries no certificate is
  sent back once with instructions to bind it or quote the cell it came
  from (`certificate_nudge` trajectory event; zero and bare years exempt).
- `aggregate('count', ...)` accepts any original column of a registered
  table (a count is over rows; an invoice number identifies one); the other
  operations still need a numeric column. Seen live: a controller trying to
  certify an invoice count was refused four ways and fell back to hand
  arithmetic. The rubric now says which relations can be rows.
- Claim review keeps large calculation proofs reviewable: beyond 12 operand
  sources the proof carries one summary (count, documents, tables, value
  range and sum) plus the first 12 in full, and id lists on calculation
  records are trimmed to a count and a sample. Previously an uncapped
  derivation (454 records, 317k characters) was dropped as `prompt_limit`
  and the field could never be judged.
- Classification rubric labels once (`semantic_classify(votes=1)`) and
  certifies the count over the saved labels; three votes only on disputed
  rows. OOLONG DocDB: $16.77 -> $2.90, 6,915 -> 895 sub-calls, 11 -> 0
  halts, 34 -> 36/50.
- Scoring: deterministic presentation normaliser
  (`rnsr.eval.metrics.normalised_match`, `scored_by="normalised"`) between
  the strict scorer and the judge: percent/ratio, currency, scale words and
  unit suffixes agree at the gold's stated precision; rounding
  disagreements stay misses. `rnsr.eval.rejudge` defaults to three passes,
  reports `normalised` and `judge_split`, and `--sample N` writes a seeded
  adjudication sample of judge-decided rows (`--adjudicated FILE` reports
  judge-vs-human agreement). `public_arms_report` shows sub-calls, nudges
  and normalised-scored counts.
- Public benchmarks under the five-arm protocol (`docs/benchmarks/public-2026-10.md`):
  FinanceBench 40-question seeded subset over 18 real filings, CUAD-long (10)
  and OOLONG (50), with `rnsr eval` systems `stuffing`, `dci`, `dci-raw`, a
  shared `--corpus-cache`, `--stratify`, `rnsr.eval.migrate_cache` to carry
  historical corpora forward, and `rnsr.eval.public_arms_report`. Arms tie
  within noise on every benchmark; DocDB alone has verified citations on
  every answer and replayable derivations on 12/20 FinanceBench numerics at
  3-4x the REPL arms' cost; the classification-vote path on OOLONG costs
  8-17x and buys nothing. July's FinanceBench predictions rescored under the
  current scorer: 29/40, against 24-25/40 today; the gap is answer
  presentation on the certificate path and judge protocol. Judge v3
  (`rnsr.eval.metrics`): rubric states method/source text is not a
  contradiction and formatting is not substance; the judge explains before a
  final-line verdict (a bare-token judge snapped to NO on long rubrics).
  `rnsr.eval.rejudge` re-scores saved answers offline with repeated passes.
  Under judge v3 on the same 40 questions: July DocDB 30, this week before the
  presentation fix 30, after it 35; classic 35, DCI 34, DCI-raw 33, prompt 30.
- Paper rewritten (second version, `docs/paper/rnsr-docdb-2026-10.html`):
  a layer-by-layer evaluation of ingestion, REPL, typed relations and the
  evidence layer across five arms and four generated corpora; aggregate
  certificate and reviewer contract; Tables 1–5; v1 notes retained in
  `docs/paper/revision-2026-10.md`.
- Baseline arms for the matter benchmark (`rnsr.eval.matter_arms`): whole
  matter in context, classic flat-string REPL, and a direct-corpus-interaction
  `dci` sandbox mode (one text file per document with `ls`/`grep`/`read`
  helpers, after arXiv:2605.05242). `matter_arms_report` compares arms per
  matter and question type. On the October matters (11–15k tokens each) all
  arms are within noise of DocDB on accuracy at 1/12–1/30 of the cost, and
  on the 999-document Test Set 6 matter (~100k tokens) all four arms remain
  within noise; see `docs/benchmarks/matters-2026-10.md`.
- Benchmark scoring: `map.json` items for free-text questions must carry
  `needs_value: false`; `fan_out` rewrites negative answers ("No", "Not
  applicable") to the not-found phrase for value fields, which mis-scored
  explicit "No" answers against "No" golds in the October runs (corrected as
  scoring pass 4). `testMatter/ts6_arms_prep.py` builds arm-neutral inputs.
- `rnsr.eval.datasets.matter_dense`: long, dense synthetic matter generator
  (375 multi-line invoices, credit notes, remittances, rate variation, stale
  demand figure, ~600k tokens) with 38 exact aggregation/set/join golds. On
  it, whole-corpus prompting answers 4/15 aggregations; classic, DCI and
  DocDB answer 15/15, the two REPL baselines by parsing the raw text; DocDB's
  claim review halts on every batch because it cannot certify an aggregate.
- `rnsr.eval.arms_bench`: one-command four-arm comparison on any matter
  directory (ingest, arms, scoring with optional repeated judge passes,
  trajectory and evidence statistics, report.md/summary.json).
  `matter_dense --heterogeneous` writes the same facts with five invoice
  layouts across PDF, DOCX, EML and scanned PNG so a single parser cannot
  cover the set. A `dci_raw` arm reads fast text extraction of the original
  files (no layout model, no tables, no OCR) to separate the value of ingest
  from the value of typed tables: on the heterogeneous matter it returns
  seven confident wrong aggregates (34 scans unreadable, never flagged) where
  the same agent over ingested text is 37/38 and DocDB 36/38.
- Aggregate certificate (`aggregate()`), certificates in `FINAL_BATCH`
  (`calcs=`), parent-executed `selection_sql`, template/decimals rendering;
  calc limits are settings, unlimited by default. On the dense matters DocDB
  is the only arm with replayable derivations (8–13 of 21 computed answers,
  37–59% key-source coverage) at parity accuracy (36–37/38); the claim
  reviewer accepts ~40% of certificates and every batch still halts, so
  trust tiers stay low. With `claim_review_certificate_policy=scope_only`
  (reviewer may support or contradict a parent-executed certificate by naming
  a scope fault, never withhold) and `embed_auto_max_chunks=1000` (no
  automatic corpus embedding), DocDB reaches 38/38 on the heterogeneous dense
  matter with 223 provider requests and 7 minutes (from 10,554 and 18), at
  3–4x the REPL baselines' cost. See `docs/benchmarks/matters-2026-10.md`.
- Root prompts are sent to Anthropic as cache-friendly blocks: the system
  prompt and the completed transcript carry `cache_control` breakpoints, so a
  growing conversation re-reads its prefix instead of re-billing it every
  iteration (`PromptSegments`; other providers receive the identical flat
  text). Cache reads/writes are priced per model (`CACHE_MULTIPLIERS`) and
  reported in `Usage`, ledger snapshots and the run-level governor.
- The claim-review loop has a circuit breaker. A resubmission whose open
  fields were all already adjudicated on unchanged evidence
  (`claim_review_max_stalls`, default 1), or more than
  `claim_review_max_rounds` rejected reviews (default 6), finalises the
  answer with those fields `unverified` (low tier) and a
  `claim_review_halted` trajectory event, rather than running to the spend
  cap and falling back to solo runs. Zero on both restores the old loop.
- Root replies without a complete code fence are salvaged when they still
  parse as statements: a lost opening fence, an XML tool-call wrapper, stray
  tags inside code, or a line of prose on either side. Prose never runs.
- Per-call usage and cost on `root_call_completed` and `sub_batch` events;
  `rnsr ingest --report` and `rnsr regress` record provider spend
  (`provider` / `judge_provider`) so a run's all-in cost is visible.
- Benchmark scoring accepts exact text or compatible scalar values; unit,
  polarity and prose ambiguity require contextual adjudication. Truly absent
  items alone form the false-positive denominator.
- Evaluation manifests bind resume to dataset/source hashes, models, settings,
  code, dependency versions and scorer identity. Changed or legacy evaluations
  require a fresh directory. Offline audits preserve historical predictions.
- Document and attachment ingestion outcomes retain completeness across resume
  and replacement. Optional format-v3 metadata preserves artifact compatibility;
  old aggregate gaps remain conservative until rebuild.
- Parent-derived table quality, support-review state and retrieval rungs reach
  per-field trust evidence and survive consensus. Disabled support review caps
  DocDB answers at medium; trust tiers require held-out calibration.
- SDK and authenticated HTTP results expose citations, evidence, health,
  support-review decisions and opaque audit references. HTTP audit timelines
  omit document content and filesystem locations.
- A production preset adds bounded execution and redacted trajectory retention
  across entry points while preserving unlimited research defaults.
- README separates historical measurements from current validation; generic
  matter/office CI coverage supplements the tuned form regression.

## 1.0.0a7

Job-grade accuracy program.

- **Autopsy + office-gen.** Misses classified by cause; `rnsr eval --benchmark office`;
  loss ledger and report-only CI autopsy.
- **Per-answer trust tiers.** `AnswerEvidence` on results, status CSV, and the
  service. Hidden-failure paths (zero-quote FINAL_BATCH, 3rd-strike, recovery)
  are tier-capped. Batch third-strike applies only to failed fields.
  Unchecked tables no longer degrade corpus health; small-n validation
  failures no longer block a large dump. Calibration metrics and `--abstain-below`.
- **Office ingest fidelity.** Sheet/slide as page + caption; eml/msg/html/zip/image
  dispatch; document metadata + content sha256; exact/near-dup detection;
  footnote/scale coercion; `net` is not a total row.
- **Corpus lifecycle.** `rnsr ingest --append` / `sdk.append`, `--replace`,
  per-file answer-csv cache.
- **Domain-neutral TaskSpec + playbook.** Legal text lives in `legal_base.json`;
  financial analysis is a playbook addon; `answers.xlsx` and `report.md`.
- **Review loop.** `rnsr review-import` writes corpus-local golden and playbook diffs.
- **Retrieval.** Per-question retrieval-recall; rung-4 default-on above a corpus
  size. Tantivy/usearch/TOC stay behind the replay gate.

## 1.0.0a6

Trust-hardening program.

- **Corpus health gate.** Ingest persists `manifest.health`. Answering
  refuses a `blocked` corpus unless `--allow-degraded`. `rnsr health`
  prints the report. Unchecked tables no longer count as trusted.
- **Default transcription.** Scans are transcribed when a vision-capable
  key exists (`transcribe_scans=auto`); ingest prints a cost estimate
  first. `--no-transcribe` opts out.
- **Aggregate-aware tables.** `_row_kind` (`data|total|subtotal|footnote|section`)
  is stamped on every extracted row. Prompt: aggregate with
  `WHERE _row_kind = 'data'`. Messy-table generator + labelled-set scorer
  (`rnsr eval-tables`).
- **Failure-mode eval.** `EvalItem.expect` (`value|absent`); needle-gen
  plants `absent` and `superseded`. `rnsr regress --max-false-positive-rate`.
- **Search-semantics contract.** `rnsr replay` plus a CI replay step.
  See `docs/search-contract.md`.
- **Containment.** Sandbox denies `sqlite3.connect` / `ATTACH`, DNS,
  raw writes to the artifact, `__stdout__` protocol injection, and
  name-spoofed `FINAL`. Guard roots are immutable tuples.
- **Offline provider fixtures.** `scripts/record_llm_fixtures.py` and
  `tests/test_llm_offline.py`. `rnsr doctor --check-models` in weekly CI.
- **Artifact versioning.** `PRAGMA user_version` + `manifest.format_version`.
  `CorpusDB` raises `ArtifactVersionError` on mismatch. `rnsr migrate`.
  Policy: `docs/versioning.md`.
- **Field-trial kit.** `rnsr audit-export` and `rnsr regress --from-review`.

## 1.0.0a5

SDK surface, spend governor, Stage 1 cells path, Test Set 6 ingest.
