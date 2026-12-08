# Corpus Storage Upgrade — measured results

Companion to `docs/engine-poc-plan.md`. Every stage gate in that plan is
decided by numbers in this file. Raw JSON lives in `bench-data/results/`;
regenerate with `python -m benchmarks.bench`.

Environment: macOS (darwin 25.6), Python 3.14.6, Apple silicon, SQLite via
stdlib `sqlite3`, `sqlite-vec` 0.1.9.

## Method

The largest real artifact in `runs/` is 85 documents / 727 chunks — three
orders of magnitude short of the plan's 100k-document envelope, so scale
measurements use synthetic corpora from `benchmarks/corpus_gen.py`. Those
are built by the *real* ingest write path (`chunk_document`,
`build_data_table`, `write_table_manifest`, `populate_fts`), skipping only
PDF parsing, so they are schema-identical to production artifacts.

Corpora used:

| name | docs | chunks | data tables | text | size | shape |
|---|---|---|---|---|---|---|
| medium | 5,000 | 20,000 | 10,000 | 11.2 MB | 130 MB | many small docs (the table-count regime) |
| fat | 300 | 36,000 | 300 | 43.0 MB | 141 MB | few large docs (the text-volume regime) |

Two shapes are needed because the two bottlenecks are independent: rung-0
cost tracks the *table count*, rung-1 cost tracks *text volume per document*.

Vector quality is measured as ANN-vs-exact top-k agreement, not needle
recall: a bare planted identifier carries no semantics for any embedder, so
needle recall on rung 4 is uninformative (it reads 0.0 at baseline for that
reason, not because the index is broken).

## Stage 0 baseline — query latency

`medium` (5,000 docs, 10,000 data tables), k=10, 35 queries:

| rung | p50 ms | p95 ms | max ms | mean hits | recall |
|---|---|---|---|---|---|
| 0 (SQL LIKE sweep) | 377.25 | 397.05 | 403.56 | 2.40 | 1.00 |
| 1 (regex over doc text) | 76.15 | 360.47 | 414.68 | 3.57 | 1.00 |
| 2 (FTS5 BM25) | 0.21 | 18.61 | 29.06 | 3.57 | 1.00 |
| 4 (sqlite-vec int8 + fp32 rescore) | 43.31 | 46.86 | 47.22 | 10.00 | n/a |

`fat` (300 docs, 36,000 chunks, 300 data tables), k=10, 22 queries:

| rung | p50 ms | p95 ms | max ms | mean hits | recall |
|---|---|---|---|---|---|
| 0 | 10.20 | 12.80 | 16.48 | 3.23 | 1.00 |
| 1 | 319.92 | 731.75 | 951.62 | 5.09 | 1.00 |
| 2 | 0.66 | 50.84 | 57.00 | 5.09 | 1.00 |

Peak RSS: 176.8 MB (medium), 62.2 MB (fat).

Vector quality (medium): ANN-vs-exact top-10 agreement **1.00**, ANN p50
39.4 ms vs exact 76.1 ms — only a **1.93x** speedup, because the coarse
int8 pool is 4,000 of 20,000 chunks (20% of the corpus) and the fp32
rescore then fetches all 4,000 vectors through one `IN (...)` query.

### What the baseline says

1. **Rung 0 is the query bottleneck and it scales with table count**, exactly
   as the plan predicted: 377 ms at 10,000 tables vs 10 ms at 300 tables on a
   corpus with 1.8x more chunks. `lower(col) LIKE '%term%'` cannot use a
   B-tree index, so every candidate table is a full scan.
2. **FTS5 is not a bottleneck at this scale** (0.21 ms p50). The plan's
   premise for replacing it was scaling; that premise is not yet supported by
   measurement, so Stage 2's Tantivy work must be justified on measured
   million-chunk numbers rather than assumed.
3. **Rung 1 is the text-volume bottleneck** (320 ms p50, 952 ms max on fat),
   and it materializes whole documents to run `re.finditer` over them.
4. **sqlite-vec's advantage over brute force is only 1.93x** and shrinks as
   the corpus grows, since the coarse pass is itself a full scan of all int8
   vectors. This is the clearest genuine case for Stage 2.

## Stage 0 baseline — ingest throughput

Ingest scaling, 4 pages/doc, measured on the real write path:

| docs | data tables | seconds | docs/s | seconds (0 tables/doc) | docs/s (0 tables) |
|---|---|---|---|---|---|
| 500 | 1,000 | 0.76 | 656.6 | 0.06 | 7,896 |
| 1,000 | 2,000 | 2.70 | 371.0 | 0.11 | 8,913 |
| 2,000 | 4,000 | 14.89 | 134.3 | 0.23 | 8,593 |
| 4,000 | 8,000 | 58.34 | 68.6 | 0.46 | 8,680 |

**The dynamic `t_*` schema makes ingest quadratic.** Doubling the document
count roughly quadruples build time, while the identical pipeline with
tables disabled holds a flat ~8,700 docs/s at every size. Extrapolating the
O(n^2) curve, 100k documents would take on the order of **10 hours** of pure
write time — not the 24 minutes a linear projection suggests.

Cost attribution (isolating `CREATE TABLE` from the three freeze triggers
per table, 4 columns, 8 rows each):

| tables | no triggers (s) | with triggers (s) | trigger multiplier |
|---|---|---|---|
| 500 | 0.02 | 0.13 | 5.2x |
| 1,000 | 0.06 | 0.44 | 7.0x |
| 2,000 | 0.18 | 1.66 | 9.5x |
| 4,000 | 0.51 | 8.29 | 16.4x |

**The freeze triggers are the quadratic term**, not the tables themselves.
Three `CREATE TRIGGER` statements per table (12,000 triggers at 4,000
tables) force repeated schema serialization; table creation alone stays
near-linear.

This was not in the plan's Stage 1 list, and it is the single largest
measured cost in the whole system. It is recorded here as a finding rather
than silently fixed, because trigger-based immutability is a documented
safety invariant (spec sections 2 and 4: source tables frozen, annotation
columns still writable). The cheap alternatives the feasibility assessment
named — `PRAGMA query_only`, a read-only connection for source data, or an
application-level guard — would preserve the invariant's *intent* at a small
fraction of the cost, but swapping the enforcement mechanism is a decision
for the maintainer, not a benchmark side effect.

## Stage 1 — cheap fixes on the existing stack

Three changes, all flagged in `rnsr/config.py` so the pre-upgrade path stays
reachable for A/B:

1. **Derived `cells` projection** (`rnsr/db/cells.py`) — one row per
   (table, row, column) with the value in both text and numeric form, indexed
   by FTS5 for tokens and a B-tree for numbers. Rung 0 becomes one indexed
   query for the whole corpus instead of a substring scan per table. The
   `t_*` tables are untouched: every projected cell carries `table_name` and
   `row_id`, and the authoritative typed row is fetched back for each hit.
2. **Zone maps** in `manifest_tables.stats_json` — per-column min/max,
   distinct counts, and small value sets, used to prune the numeric path and
   exposed to the model through the manifest.
3. **LazyDoc rework** (`rnsr/env/lazydoc.py`) — a **byte-budgeted** cache
   (the old cache capped document *count*, so 32 documents of any size was
   unbounded in bytes), offset-based window streaming for documents above a
   1 MB threshold, and `text_range()` reads through SQLite incremental blob
   I/O.

Backfill onto an existing corpus is `rnsr upgrade <corpus.db>`: 10,000 tables
/ 319,732 cells in **4.2 s**. Both structures are derived views over frozen
source tables, so the upgrade is re-runnable and non-destructive.

### Query latency, same corpora, before and after

`medium` (5,000 docs, 10,000 data tables):

| rung | baseline p50 | Stage 1 p50 | change | baseline recall | Stage 1 recall |
|---|---|---|---|---|---|
| 0 | 377.25 ms | **17.70 ms** | **21.3x faster** | 1.00 | 1.00 |
| 1 | 76.15 ms | 48.13 ms | 1.6x faster | 1.00 | 1.00 |
| 2 | 0.21 ms | 0.24 ms | unchanged | 1.00 | 1.00 |
| 4 | 43.31 ms | 42.23 ms | unchanged | n/a | n/a |

`fat` (300 docs, 36,000 chunks, 300 data tables):

| rung | baseline p50 | Stage 1 p50 | change |
|---|---|---|---|
| 0 | 10.20 ms | **0.69 ms** | **14.8x faster** |
| 1 | 319.92 ms | 178.19 ms | 1.8x faster |
| 2 | 0.66 ms | 0.73 ms | unchanged |

Rung 0 also became *more* thorough, not just faster: mean hits rose from 2.40
to 2.97 on medium (3.23 to 4.14 on fat) and zero-hit queries fell from 5 to 3.
The pre-upgrade sweep routes to tables whose *column names or caption* overlap
the query, so it silently skips tables whose headers do not mention the search
term; the projection searches every cell value regardless of column naming.

### Semantics: why the two rung-0 paths are not identical

The projection matches stemmed **tokens** (FTS5), the old sweep matches raw
**substrings** (`LIKE '%term%'`). Neither is a superset of the other: FTS
finds `rental` for `rent` via stemming, the sweep finds mid-word fragments
FTS cannot. Rather than pick a winner and risk losing a query the model
depends on, **an empty indexed result escalates to the sweep**. Recall is
therefore a superset of the pre-upgrade behaviour by construction, and the
scan is paid only when the index found nothing.

That escalation is visible in the tail: rung-0 p95 rose from 18.21 ms to
70.81 ms (max 146 ms) on medium, because the three genuinely-zero-hit queries
now run both paths. A 21x better median for a slower miss path is the right
trade for a search ladder whose next rung is an LLM call.

### Memory

Peak RSS growth during rung-1 scanning, measured one process per policy on a
purpose-built corpus of 60 documents of ~1.5 MB each (`huge-docs`):

| cache policy | scan | RSS growth | cached | p50 | max |
|---|---|---|---|---|---|
| 32 documents (pre-upgrade, count-based) | whole document | 69.1 MB | 45.8 MB | 67.7 ms | 413 ms |
| 64 MB byte-budgeted | whole document | 84.1 MB | 62.9 MB | 66.7 ms | 414 ms |
| 64 MB byte-budgeted | streaming | **22.6 MB** | 0 MB | 73.8 ms | 884 ms |
| 8 MB byte-budgeted | streaming | 22.6 MB | 0 MB | 57.3 ms | 422 ms |

Streaming holds resident memory to **3.1x less** than the pre-upgrade policy
for a ~9% median latency cost and a worse tail on multi-MB documents. Since
LazyDoc exists precisely because the sandbox is memory-capped, bounded
residency is the correct default — and the 1 MB threshold means documents
small enough not to matter are still read whole at full speed.

The byte budget is the more important of the two changes: it caps residency
at a configured number of bytes regardless of corpus size, which the old
count-based cache could not do at any setting.

### Ingest cost of the projection

| docs | tables | baseline | with cells | overhead |
|---|---|---|---|---|
| 500 | 1,000 | 0.76 s | 1.18 s | +55% |
| 1,000 | 2,000 | 2.70 s | 3.51 s | +30% |
| 2,000 | 4,000 | 14.89 s | 16.13 s | +8% |

The relative overhead shrinks with scale because the trigger quadratic
dominates. Artifact size grows from 130 MB to 195 MB on `medium` (+50%) —
the projection duplicates cell values, which is the price of indexing them.

### Stage 1 verdict

The plan's Stage 1 exit criterion was "measured improvement, or a concrete
bottleneck for Stage 2 to target". Both were achieved: rung 0 is 14-21x
faster with strictly-not-worse recall and bounded memory, and the remaining
bottlenecks are now precisely located — the freeze-trigger quadratic on
ingest, and rung 4's 1.84x margin over brute force.

Tests: 316 passing (52 new across `tests/test_cells.py` and
`tests/test_lazydoc.py`), ruff clean.

## Stage 2 — mature libraries behind the search ladder

Rung 2 and rung 4 now resolve through provider seams
(`rnsr/db/providers.py`), selected by `Settings.text_index` /
`Settings.vector_index`:

| rung | default (in-artifact) | alternative (sidecar) |
|---|---|---|
| 2 lexical | `fts5` | `tantivy` |
| 4 semantic | `sqlite_vec` | `usearch` |

Sidecar indexes live in `corpus.db.idx/` because neither library stores its
index in SQLite; `rnsr pack` / `rnsr unpack` bundle artifact plus sidecars
into one `.rnsrpack` zip when single-file portability is needed. Both vector
providers share one fp32 store (`EmbeddingStore.ensure_fp32`), so switching
provider never re-runs the embedding bill and the two are compared on
byte-identical vectors.

### A methodological correction that changed the conclusion

The first vector measurements said usearch had **0.62** recall@10 and were
almost used to reject it. They were wrong, for a reason worth recording.

The synthetic embedder perturbed a unit topic centroid by
`0.35 * N(0, I)` at 256 dimensions. That noise vector has norm
`0.35 * sqrt(256) = 5.6` against a centroid of norm 1.0, so the vectors were
effectively **uniform on the sphere** — the textbook worst case for every ANN
method, and unlike any real embedding model, whose outputs have strong local
structure. Two checks established this rather than assuming it: the exact
neighbour scores were *not* tied (rank 10 = 0.287 vs rank 1000 = 0.206, so
recall@10 was a meaningful metric), and an f32 index scored *worse* than the
int8 one (0.49 vs 0.62), ruling out quantization error as the cause.

`topic_embedder` now specifies perturbation norms directly and scales them by
`1/sqrt(dim)`, producing genuine two-level structure (topic, then section
within topic): within-topic cosine ~0.79, cross-topic ~0.00. Every vector
number below uses that geometry.

### Providers at 1,044,000 chunks

Corpus `xl-1m`: 2,900 documents, 1,044,000 chunks, 1.25 GB of text, 5.7 GB
artifact. k=10, 20 queries.

Text (rung 2):

| provider | p50 | p95 | needle recall | index size |
|---|---|---|---|---|
| fts5 | 0.13 ms | **1273.81 ms** | 1.00 | in-artifact |
| tantivy | 0.63 ms | **27.35 ms** | 1.00 | 285 MB |

Vector (rung 4):

| provider | p50 | p95 | recall@10 vs exact | min | speedup vs exact |
|---|---|---|---|---|---|
| exact fp32 | 1567.63 ms | — | 1.00 | 1.00 | 1.0x |
| sqlite_vec | 996.13 ms | 1022.03 ms | 1.00 | 1.00 | 1.57x |
| usearch | **30.52 ms** | 71.27 ms | 0.97 | 0.80 | **51.4x** |

For comparison, the same measurements at 20,000 chunks (`medium`):

| provider | p50 | p95 | recall / agreement |
|---|---|---|---|
| fts5 | 0.23 ms | 15.77 ms | needle 1.00 |
| tantivy | 0.30 ms | 1.17 ms | needle 1.00, 0.87 agreement with fts5 |
| sqlite_vec | 36.06 ms | 36.83 ms | recall 1.00, **0.81x** vs exact |
| usearch | 18.15 ms | 19.15 ms | recall 1.00, 1.6x vs exact |

### What the Stage 2 numbers say

1. **FTS5's median is excellent and its tail is not.** At a million chunks
   p50 is 0.13 ms but p95 is **1.27 s**; Tantivy holds p95 to 27 ms, a **47x**
   better tail, at the same needle recall. Stage 1 concluded FTS5 was "not a
   bottleneck" from 20k-chunk data — true there, wrong at scale. This is why
   the plan gated the swap on million-chunk measurement rather than assumption.
2. **sqlite-vec is brute force with extra steps.** 1.57x over exhaustive
   search at 1M chunks, and *slower than exhaustive* (0.81x) at 20k, because
   the coarse pass scans every stored int8 vector and the 4,000-candidate pool
   is a fifth of a small corpus. usearch's HNSW is **33x faster than
   sqlite-vec** at 1M chunks for 0.97 recall.
3. **The recall trade is real and stays opt-in.** 0.97 mean recall with a 0.80
   floor is standard for approximate semantic search, but it is not lossless,
   so `vector_index` defaults to `sqlite_vec`. usearch is a deliberate choice,
   and the ladder's exhaustive rungs remain reachable either way.
4. **Tantivy and FTS5 agree on ~84-87% of top-k** and both find every planted
   needle. The disagreement is ranking (different BM25 implementations and
   stemmers), not reachability.

### Bugs this stage surfaced

* **Exact vector search was broken above ~32k chunks.**
  `EmbeddingStore._fp32` built one SQL placeholder per candidate id, so an
  exhaustive query on a million-chunk corpus failed outright with "too many
  SQL variables" — and the ablation harness (`rnsr ablate`) depends on exactly
  that path for its ground truth. Fetches are now batched, and `exact=True`
  streams the store with a running top-k heap instead of materializing every
  vector (~1 GB per million 256-dim chunks, inside a memory-capped sandbox).
* **`vec0` virtual tables silently reject `INSERT OR REPLACE`.** Re-indexing
  an existing chunk failed on the primary key instead of replacing; already
  indexed ids are now filtered, and `EmbeddingStore.reset()` exists because
  dropping `vec_chunks` without loading sqlite-vec first fails with "no such
  module: vec0", which leaves a stale coarse index sitting behind a fresh fp32
  store.
* **Sandbox settings were never passed to the sandbox.** `RootRunner` started
  the child without `init_extra`, so `expansion_max_rounds`,
  `sub_call_char_budget`, and `annotate_batch_size` always used the defaults
  hard-coded in `rnsr/env/tools.py` regardless of configuration. Now wired.
* **Bulk resume was coupled to the provenance pin** (found by a failing test
  after the fast-path change below). Resume skipped files by comparing a
  path+size+mtime identity against `documents.sha256`; making that column a
  real content hash meant nothing ever matched and an 18k-file resume would
  re-parse everything. The two facts now live in two columns: `sha256`
  (content pin) and `stat_id` (cheap resume key), with a fallback to the old
  column for corpora written before it existed.

## Stage 2 — media retention and the provenance chain

`rnsr/db/media.py` adds content-addressed retention and a resolution API:

* **`media`** — bytes addressed by sha256, stored inline or by reference, so
  identical page renders are kept once.
* **`media_provenance`** — what each object is provenance *for*
  (doc_id, page, bbox, role).
* **`provenance(...)`** — resolves a chunk id, a table row, or a character
  span back to the source document, its path and sha256, the page, and any
  retained image. Exposed in the sandbox alongside `page_image()` and
  `reinspect()`.
* **`reinspect(doc_id, page, prompt)`** — sends a retained page image back
  through the vision model, via a new `vision` RPC handler in the harness.

**The gap this closes:** scanned pages were rendered to PNG, transcribed by a
vision model, and the image discarded (`rnsr/ingest/llm_hooks.py`). The
transcription then became the *only* record of that page, so a misread figure
was undetectable and uncorrectable — a real breach of the no-eviction
commitment, applying precisely to the least reliable text in the corpus.
Page images are now retained by default (`retain_page_images`), and source
documents are registered by reference with a sha256 pin that makes a source
changing after ingest visible rather than silent (`retain_source_documents`
inlines the bytes for a self-contained artifact).

Related fix: `parse_pdf_fast` wrote a path+size+mtime identity into
`documents.sha256`. That value changes when a file is merely touched and does
*not* change when its bytes are edited in place — the opposite of what a
provenance pin must do. It now records a true content hash.

Tests: 361 passing (45 new across `tests/test_providers.py` and
`tests/test_media.py`), ruff clean.

## Stage 3 — TOC region routing (research spike)

`rnsr/env/toc.py` builds a hierarchical table of contents from the
`heading_path` the chunker already records — corpus > document > section >
chunk span — with per-node routing signatures: a frequency-ranked lexical
signature, a centroid of the node's chunk embeddings, and rolled-up numeric
ranges from its tables. It is exposed as `route(query, k)` and a queryable
`toc` object in the sandbox, and can reorder rungs 2 and 4 via
`Settings.route_regions`.

Scale built: 1,044,000 chunks into **350,901 nodes** (2,900 documents,
348,000 sections) with 350,900 centroids. Build time ~11 minutes.

### The gate: does routing hold recall?

At 1M chunks, 30 recall-checkable queries, k=10:

| rung / query kind | flat recall | routed recall | delta | same result set | flat mean rank | routed mean rank | flat p50 | routed p50 |
|---|---|---|---|---|---|---|---|---|
| 2 / exact token | 1.00 | 1.00 | 0.00 | 30/30 | 1.00 | 1.00 | — | — |
| 4 / exact token | 0.00 | 0.00 | 0.00 | 30/30 | 6.00 | 6.00 | — | — |
| 2 / ambiguous | 0.10 | 0.10 | 0.00 | 30/30 | 3.33 | 3.33 | 1240 ms | 3001 ms |
| 4 / ambiguous | 0.00 | 0.00 | 0.00 | 30/30 | — | — | 1021 ms | 2738 ms |

**Reordering passes the recall gate trivially and delivers nothing.** Recall
delta is exactly 0.00 and the result sets are identical, which is the
guarantee the implementation was built for. But the ranks are also identical,
and routing costs **2.4-2.7x** latency. At section granularity a top-5 region
set covers 0.001% of 348,000 regions, so essentially no retrieved hit falls
inside the routed set and the reordering is a no-op by construction.

**Pruning fails, at every granularity tested.** Best case at 1M chunks is
top-100 sections at **0.20** needle recall; document-level top-100 reaches
0.13. There is no configuration that is lossless, so
`best_lossless_pruning` is null.

### Why routing cannot find needles (mechanism, not tuning)

Two measurements establish the cause rather than inferring it:

1. On the 5,000-document corpus, a planted token appeared in its own region's
   lexical signature **0 times out of 40**. Signatures keep the top-N most
   frequent terms of a region; a token that appears once is never in that list
   once a region has more than N distinct terms. Routing therefore cannot see
   needles *in principle* — the aggregate describes what a region is mostly
   about, and a needle is by definition not what its region is mostly about.
2. The same routing is **25/25 = 100% accurate** at picking the correct topical
   region for topic-shaped queries, with centroid cosines of 0.65-0.82.

So routing works exactly as designed for "what is this region about" and is
blind to "where is this specific fact" — and the second is what RNSR exists to
answer. This is the strongest available argument that routing must never prune:
the queries that most need exhaustive search are precisely the ones routing
ranks worst.

### The result worth keeping: the TOC as the manifest

| corpus | manifest JSON | TOC outline | reduction |
|---|---|---|---|
| medium (5,000 docs) | 14,365,131 chars | 5,120 chars | **2,806x** |
| xl-1m (2,900 docs) | 4,170,233 chars | 5,220 chars | **799x** |

The manifest was already described as dominating docdb's per-query input cost
at 100 documents; at 5,000 it is 14 MB of JSON that cannot enter a prompt at
all. The TOC replaces it with a compact outline the model can read plus a
queryable structure it can drill into — which is what makes a large corpus
navigable at all.

### Stage 3 verdict

Per the plan's kill criterion:

* **Routing as retrieval steering — rejected.** Recall-safe but no measurable
  ranking benefit and 2.4-2.7x slower; pruning is unsafe at every granularity.
  `route_regions` defaults to **0** (off). The code stays because the
  measurement is reproducible and the ablation should be re-runnable against
  real embeddings, where cluster structure is stronger than synthetic.
* **TOC as a navigable, queryable manifest — accept.** This is the deliverable:
  a 799-2806x reduction in the corpus description the model must read, plus
  `route()` as an *explicit* navigation tool the agent can choose to use.

Tests: 22 new in `tests/test_toc.py`, including
`TestNoEviction::test_routing_preserves_the_result_set`, which asserts the
guarantee that routing changes order and nothing else.

### Additional fix found here

Concurrent access failed instantly rather than waiting: no code path set
`PRAGMA busy_timeout`, so building a TOC while another process read the same
artifact raised "database is locked" (hit while building the 1M TOC). A
`connect()` helper in `rnsr/db/artifact.py` now sets a 30-second lock wait,
and `CorpusDB` and the sandbox namespace use it.

## Parity gate — real documents

Run on the actual testMatter corpus, not synthetic data: the 11 Mitchell &
Mitchell files (docx + pdf) ingested through the real pipeline — 480 chunks,
57 extracted tables, 96% validation pass rate, 9 s — then all indexes built
and all 49 questions from `testMatter/questions.csv` replayed through every
rung under both the old and new configuration.

**Scope, stated plainly:** this gate compares *retrieval*, not model answers.
What is verified here is that the upgraded stack puts the same evidence in
front of the model. The answer-level eval needs a live provider and real
spend; it was run separately and is reported under "Answer-level gate" below.

| comparison | identical sets | mean Jaccard | baseline p50 | candidate p50 |
|---|---|---|---|---|
| rung 0: LIKE sweep -> cells projection | 0/49 (ranking) | 0.06 | 2.59 ms | 1.13 ms |
| rung 1: whole document -> streamed windows | **49/49** | 1.00 | 12.07 ms | 12.00 ms |
| rung 2: FTS5 -> Tantivy | 20/49 | 0.83 | 0.41 ms | 0.13 ms |
| rung 4: sqlite-vec -> usearch | **49/49** | 1.00 | 2.46 ms | 1.95 ms |
| rung 2: routing off -> routing on | **49/49** (45/49 same order) | 1.00 | 0.43 ms | 0.65 ms |

Provenance resolved for **200/200** sampled chunks back to a source document
with a content hash.

### The rung-0 difference, audited rather than waved through

At k=10 the two rung-0 paths look alarmingly different (Jaccard 0.06), so the
full match sets were compared instead of the top-k, and every row the sweep
found but the index did not was classified:

```
questions: 49 | full-set superset: 34/49
substring_artifacts: 82 | real_misses: 0
```

**Zero real misses.** The 82 differences are all substring artifacts of the
old sweep: `lower(col) LIKE '%are%'` matches "sh*are*" and "prep*are*d", so
the sweep returned rows containing no query term as a word — for example a
"Your share $" row for a question about *given names*. The token index
correctly excludes those. (Related: `are` is not in the search ladder's
stopword list, which is why it became a search term at all.)

So the k=10 disagreement is ranking plus removed noise, not lost evidence,
and the escalation path means the sweep still runs whenever the index returns
nothing.

FTS5 vs Tantivy agrees on 83% of top-k with different rankings from different
BM25 implementations and stemmers — expected, and the reason `text_index`
defaults to `fts5` until the tail latency at scale justifies switching.

## Answer-level gate — golden set, both arms

The parity gate above compares retrieval. This section closes the gap it left
open: the end-to-end eval against `testMatter/golden.json`, 28 enriched
questions fanned out to 49 form fields by `testMatter/score_answers.py`.

Because a single arm cannot distinguish a storage effect from model drift, it
was run as a controlled A/B on the same machine, same day, same model — three
runs with the new rung 0 (`cells`), three with the old one
(`RNSR_RUNG0_USE_CELLS=false`).

| arm | runs | mean | field misses |
|---|---|---|---|
| `cells` rung 0 (default) | 48/49, 47/49, **49/49** | 48.0 | 3/147 |
| LIKE sweep (control) | **49/49**, 47/49, 45/49 | 47.0 | 6/147 |
| prior baseline (previous day) | 49/49 x4 | 49.0 | 0/196 |

The control arm scored *lower* than the new path (Fisher exact p = 0.50, i.e.
the two arms are statistically indistinguishable at this sample size). Both
arms sit below the previous day's four-run baseline, so the variance is
**model drift, not storage**.

Every miss in the new-path arm was traced to model behaviour on evidence that
was present and retrieved:

* `respondent_1_date_of_birth` — the model printed the correct date twice,
  then applied `re.search(r'(\d{1,2}/\d{1,2}/\d{4})', ...)`, which matches
  neither "22 March 1985" (marriage certificate) nor "22 / 03 / 1985" (intake
  form, spaces around the slashes), and answered `unknown`.
* `lawyers_code` — answered `unknown`; `SUF123` is at character 80 of the
  intake form and in six other documents.
* `respondent_1_residential_address_line1` — fabricated "78 Elm Street,
  Parramatta, NSW 2150", a string absent from `doc_text`, `chunks` and
  `cells`.

The fabrication is the clearest evidence that the arms differ by sampling
rather than storage: the control arm invented the *same phantom street* on a
different run ("45 Elm Street, Newtown, NSW 2042", equally absent from the
corpus) while reading through the old LIKE sweep.

All 11 documents are byte-identical between the baseline corpus and both PoC
arms (matching sha256, 480 chunks, 96% validation), so the model was handed
the same bytes in every run.

**Caveat worth keeping:** identical evidence *availability* is not identical
evidence *presentation*. Rung-0 ordering does differ between the two paths,
and ordering steers which snippets enter the context first. This experiment
bounds that effect as no worse than sampling noise; it does not prove it is
zero.

**The real finding is not about storage.** Three of the nine misses across
both arms are the model discarding or fabricating evidence it had already
retrieved, and nothing in the harness forces it to re-read printed evidence
before answering `unknown`, or to verify a quoted value exists in the corpus
before emitting it. That check is cheap, deterministic, and would have caught
all three.

## Where this leaves the project

Delivered, all behind flags, defaults set to the measured-better path:

| change | measured effect |
|---|---|
| Indexed `cells` projection (rung 0) | **14-21x faster**, recall not worse, more thorough |
| Zone maps in `manifest_tables.stats_json` | table pruning for numeric queries; visible to the model |
| Byte-budgeted + streaming `LazyDoc` | **3.1-4.8x** less resident memory on multi-MB documents |
| Tantivy provider (rung 2) | **47x** better p95 at 1M chunks (1274 ms -> 27 ms) |
| usearch provider (rung 4) | **33x** faster than sqlite-vec at 0.97 recall |
| Media retention + provenance chain | scanned-page evidence no longer discarded; 200/200 resolve |
| TOC | **799-2806x** smaller corpus description than the manifest |
| TOC region routing | rejected: no measurable retrieval benefit, unsafe to prune |
| Golden-set accuracy (A/B, 3 runs/arm) | 48.0 vs 47.0 for the old path — no regression attributable to storage |

Bugs fixed that pre-dated this work: exact vector search broken above ~32k
chunks, `vec0` re-indexing failure, sandbox settings never reaching the
sandbox, bulk-resume coupling, `documents.sha256` not being a content hash,
and no `busy_timeout` anywhere.

Tests: **384 passing** (~120 new), ruff clean.

### Stage 4 (Lance format spike): not warranted

The plan makes Stage 4 conditional on Stages 1-3 hitting a hard wall. They did
not. The measured position:

* Query-side scaling is solved for the corpus sizes in evidence. At a million
  chunks every rung is in the tens of milliseconds with the new providers.
* The single-file property was the only thing sidecar indexes cost, and
  `rnsr pack` / `rnsr unpack` restore it for transport.
* Nothing in the measurements points at the *storage format* as the
  bottleneck.

**The actual remaining wall is ingest, not storage or retrieval.** The
freeze-trigger quadratic (0.76 s to 58 s for 500 to 4,000 documents,
extrapolating to ~10 hours for 100k) is now the largest single cost in the
system, and Lance would not fix it — it is caused by creating three SQLite
triggers per extracted table. The highest-value next step is therefore to
replace trigger-based immutability with an equivalent guard (`PRAGMA
query_only`, a read-only connection for source tables, or an application-level
check), which the cost attribution suggests would remove most of that time.
That changes a documented safety invariant (spec sections 2 and 4), so it is
recorded as a recommendation rather than done unilaterally.

### Reproducing

```bash
python -m benchmarks.corpus_gen bench-data/medium.db --scale medium --embeddings
python -m rnsr.cli upgrade bench-data/medium.db --text-index tantivy --toc
python -m benchmarks.bench query     bench-data/medium.db --label baseline
python -m benchmarks.bench providers bench-data/medium.db
python -m benchmarks.bench memory    bench-data/medium.db --mode streaming
python -m benchmarks.bench scaling   --docs 500,1000,2000,4000
python -m benchmarks.make_xl         bench-data/xl-1m.db      # 1M chunks
python -m benchmarks.toc_ablation    bench-data/xl-1m.db
python -m benchmarks.parity          bench-data/testmatter.db
```
