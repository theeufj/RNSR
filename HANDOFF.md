# Handoff: running DocDB-RLM against the matter corpus

This is the runbook for testing DocDB-RLM against the fable-replicate
matter set (the 18,000+ file corpus). One command ingests the corpus into
a single SQLite artifact and answers the questions CSV in the exact format
fable-replicate's grader expects. Your corpus directory is **never written
to** — all state lives under `--work-dir`.

## 1. Setup (once, ~5 minutes)

Requirements: macOS (Apple Silicon is what this was tuned on) or Linux,
Python 3.11+, ~2× the corpus size in free disk for the artifact.

```bash
git clone git@github.com:theeufj/RNSR.git
cd RNSR
python3 -m venv .venv
.venv/bin/pip install -e ".[ingest]"
```

Create `.env` in the repo root (gitignored — never commit it):

```
ANTHROPIC_API_KEY=sk-ant-...
RNSR_PROVIDER=anthropic
```

That's the only required key. (`GOOGLE_API_KEY` / `RNSR_EMBED_MODEL` are
only needed for the optional vector-search rung; the matter runs did not
need it.)

Sanity check:

```bash
.venv/bin/rnsr --help        # should list: ingest, query, gate, eval, answer-csv, ablate
```

## 2. Pilot first (~$2–10, ~15 minutes)

Do **not** start with the full question set. Run 10 questions end to end
to confirm the corpus parses, answers come back, and the cost per question
is what you expect:

```bash
head -n 11 /path/to/questions.csv > /tmp/pilot.csv   # header + 10 questions

.venv/bin/rnsr answer-csv \
  --corpus /path/to/matter-corpus \
  --questions /tmp/pilot.csv \
  --output out/pilot \
  --work-dir runs/matter \
  --fast-ingest
```

The first run pays the one-time ingest (see timings below); the questions
themselves then run 3-at-a-time. Check `out/pilot/answers_chunk1.csv`
looks sane, and check spend in the console summary before scaling up.

## 3. The full run

```bash
.venv/bin/rnsr answer-csv \
  --corpus /path/to/matter-corpus \
  --questions /path/to/questions.csv \
  --output out/full \
  --work-dir runs/matter \
  --fast-ingest \
  --concurrency 3
```

Output contract (matches fable-replicate's verify step exactly):
`out/full/answers_chunk1.csv` with header `ground_truth_question,model_answer`,
questions verbatim in input order, no empty answers. Questions whose answer
is not in the corpus get the phrase `Not found in matter corpus`.

If your questions CSV uses a different column name, pass
`--question-col <name>`.

Then grade with fable-replicate's grader as usual, pointing it at
`out/full`.

## 4. What it costs and how long it takes

These planning estimates describe the earlier capped workflow. They are not
runtime or spend guarantees for the current uncapped defaults.

| Stage | Time | API cost |
|---|---|---|
| Ingest, 18k files (`--fast-ingest`) | ~10–40 min depending on page counts (parses in parallel across cores−2 workers; measured 850–4,600 pages/s on M-series) | $0 — no LLM calls |
| Per question | ~1–3 min wall each, 3 concurrent | typically $0.05–0.30 in the earlier workflow |
| 100 questions | a few hours | previously estimated at $10–40 |

Queries default to bounded caps (`RNSR_MAX_ROOT_ITERS=32`,
`RNSR_MAX_SUB_CALLS=128`, `RNSR_MAX_WALL_S=600`, `RNSR_MAX_SPEND_USD=2` per
question, scaled sub-linearly for batches) and a run-level spend ceiling of
`RNSR_RUN_SPEND_CEILING_USD=25` (with `RNSR_MAX_IN_FLIGHT_REQUESTS=8` and
`RNSR_MAX_REQUESTS_PER_MINUTE=120`). Raise `RNSR_RUN_SPEND_CEILING_USD` for
large full runs, or opt into unlimited research caps explicitly with
`RNSR_PROFILE=research` (or setting any cap to `0`). In-flight requests can
still add cost once admitted.

Individual provider calls and code cells enforce per-operation timeouts.
Under bounded defaults, transient root-request failures retry up to
`RNSR_ROOT_MAX_ATTEMPTS=3` times; under `RNSR_PROFILE=research` (all four
query caps at `0`), transient failures retry until success or cancellation.
Terminal provider errors always end in error.

## 5. Resume semantics (crashes are cheap)

Everything checkpoints. **Rerun the identical command and it resumes:**

- **Ingest** checkpoints per document into `corpus_*.db.ingesting` under
  `runs/matter/corpora/`. A crash at file 17,999 resumes at 17,999, not 0.
  Already-ingested files are skipped by a stat-based identity
  (path+size+mtime — if you touch/replace corpus files mid-ingest they
  will be re-ingested as new).
- **Answers** checkpoint to `runs/matter/answers_partial.jsonl` after each
  question. Interrupting a 100-question run at 60 preserves those completed
  answers; the rerun answers the remaining 40 and re-emits the full CSV.
  In-flight requests may already have accrued spend when interrupted.
- The finished corpus artifact is cached — later runs with more questions
  skip ingest entirely.

## 6. Scanned pages

`--fast-ingest` extracts text layers only. Pages with no text layer
(scans) are counted and reported at the end of ingest as
`scanned_pages_untranscribed` — check that number. If it is material,
rerun with `--llm` added: scanned pages are transcribed by the vision
model during ingest (adds roughly $0.005–0.01 per scanned page; the rerun
only processes what's missing).

## 7. Troubleshooting

- **`PARSE FAILED <file>`** lines during ingest: that file is skipped and
  counted in `parse_failed`; the run continues. Common cause in the wild:
  HTML or zero-byte files with a `.pdf` extension.
- **All parses failed** → the run aborts *before* finalizing rather than
  producing an empty corpus. Usually means the `--corpus` path is wrong.
- **Network blips mid-run**: transient root API failures retry with backoff
  and individual request timeouts. Fully uncapped queries keep retrying
  until success or cancellation. Terminal failures are recorded as errors.
- **Want to inspect an answer?** Each question's full REPL trajectory is
  under `runs/matter/` — every answer is backed by verified verbatim
  quotes or SQL lineage, so misses are auditable, not mysterious.

`runs/` is git-ignored and can reach hundreds of MB (full trajectories
are the default). Defaults keep content verbatim, unencrypted, and
forever (`RNSR_TRAJECTORY_CONTENT=full`, empty `RNSR_TRAJECTORY_KEY`,
`RNSR_TRAJECTORY_RETENTION_DAYS=0`). Prune by deleting old run
directories; on shared machines set `redacted` content, a Fernet key,
and a non-zero retention window in `.env`.

## 8. Guardrails already in place

- The corpus directory is opened read-only; nothing under `--corpus` is
  ever created, modified, or deleted.
- Ground-truth / rubric files must never be passed to this side — the
  answering process should only ever see the corpus and the questions CSV.

## 9. Running a field trial

The goal is a miss list you can publish, not a pile of trajectories that
quote the matter.

1. **Redact at write time** if the packet will leave the machine. In `.env`:

   ```
   RNSR_TRAJECTORY_CONTENT=redacted
   RNSR_TRAJECTORY_KEY=<fernet key from `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`>
   RNSR_TRAJECTORY_RETENTION_DAYS=14
   ```

   `redacted` replaces document-bearing fields with a length + digest;
   `metadata` drops them. Encryption is at rest on the work directory.

2. **Run as usual** (`answer-csv --work-dir … --output …`). Check
   `rnsr health <corpus.db>` before spending; `--allow-degraded` if you
   accept a degraded grade.

3. **Export the packet** (no trajectories copied):

   ```
   rnsr audit-export --work-dir runs/matter --out out/trial
   ```

   That writes `out/trial/evidence/<qid>.json` (answer, verified quotes,
   SQL, pages, status, corpus health) and `out/trial/review.csv`
   (`qid, answer, reviewer_mark, note`).

4. **Mark the review sheet** (`correct` / `wrong` plus a note) and score:

   ```
   rnsr regress --from-review out/trial/review.csv --out out/trial
   ```

   `review_misses.json` is the publishable miss list. Trajectories stay
   under `--work-dir` and can be deleted after the review.
