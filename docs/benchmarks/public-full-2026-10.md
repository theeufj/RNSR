# Public benchmarks, full multi-repeat protocol — October 2026 (provisional)

Run dir: `runs/public-full/` (git-ignored). Protocol: identical models (`claude-sonnet-5-5` root, `claude-haiku-5-5` sub-calls/review), identical caps (`RNSR_MAX_ROOT_ITERS=24`, `RNSR_MAX_WALL_S=600`, `RNSR_MAX_SPEND_USD=2`, `RNSR_RUN_SPEND_CEILING_USD=80`), shared corpus cache, three repeats (`--repeat 3`), Wilson 95% intervals, paired McNemar / bootstrap CIs, gold overlay (`rnsr/eval/datasets/financebench_overlay.json`), and judge v4 (`4-values-must-match`: matching verdict word with a conflicting value is NO; un-retracted dual values are NO).

> **Provisional status.** The October full runs paused on 23 October 2026 when the Anthropic monthly API limit was reached: DocDB has one complete FinanceBench repeat and no OOLONG run, and the answers below were produced by the October code, before the December prompt, routing and trust-tier changes.
>
> **Judging.** The 26 October judge-v4 re-scoring used a 400-token judge output cap that truncated `gemini-3.8-flash` before its verdict line on ~20% of judged rows and counted the missing verdicts as NO (deflating totals by 10–19 rows per arm; see `CHANGELOG.md`). Those totals are withdrawn. The FinanceBench table below was re-judged on 9 December 2026 under the fixed scorer (`JUDGE_MAX_TOKENS = 2000`, failed calls retried and never counted as votes): 14 runs, three passes each, zero failed judge calls, zero `judge_unavailable` rows. It is still a single-judge result (`gemini:gemini-3.8-flash`); the second judge (`anthropic:claude-haiku-5-5`) and the adjudication sample have not been run. The OOLONG figures were not re-judged in December and are as scored on 23 October under judge v3; the truncation barely touched them (at most one row per run had two or more failed judge calls).

## FinanceBench — 113 questions answered by every arm

Real SEC 10-K/10-Q filings; 37 `numeric` and 76 `textual` questions. Closed-book receives only the question and filing name (no documents) to measure public-benchmark recall.

| Arm | Correct | Accuracy (95% CI) | Repeats min–max | Cap hits | Normalised / Judge-scored | Spend | Latency p50 | Verified citation | Replayable numeric |
|---|---|---|---|---|---|---|---|---|---|
| Closed book (no documents) | 46 / 113 | 40.7% (32%–50%) | – | 0 | 0 / 44 | $0.29 | 3.6 s | 0 / 113 | 0 / 37 |
| Whole document in context | 87 / 113 | 77.0% (68%–84%) | – | 0 | 1 / 83 | $42.48 | 6.5 s | 0 / 113 | 0 / 37 |
| Classic (flat string in REPL) | 91 / 113 | 80.5% (72%–87%) | 91–93 (3×) | 0 | 5 / 68 | $2.74 | 12.5 s | 0 / 113 | 0 / 37 |
| DCI (ingested text, per file) | 90 / 113 | 79.6% (71%–86%) | 89–91 (3×) | 0 | 7 / 66 | $3.23 | 12.8 s | 0 / 113 | 0 / 37 |
| DocDB (1 repeat complete) | 88 / 113 | 77.9% (69%–85%) | – | 0 | 2 / 83 | $9.46 | 26.1 s | **112 / 113** | **22 / 37** |

### Paired McNemar and bootstrap differences (identical 113 questions)

- Every reading arm clears closed-book recall by **+36.3 to +39.8 percentage points** ($p < 0.001$ exact McNemar).
- No two reading arms differ significantly on accuracy:
  - Classic vs DocDB: +2.7 pts (95% CI -3%…+9%, $p = 0.55$, 7 vs 4 discordant pairs).
  - DCI vs DocDB: +1.8 pts (95% CI -4%…+7%, $p = 0.75$, 6 vs 4 discordant pairs).
  - Whole document vs DocDB: -0.9 pts (95% CI -7%…+5%, $p = 1.00$, 6 vs 7 discordant pairs).
- On numeric questions (37 items): Closed book 19/37, Whole document 31/37, Classic 31/37, DCI 32/37, DocDB 32/37.
- Auditability: DocDB is the only arm producing parent-verified citations (112/113) and replayable derivations (22/37 numeric questions), at 2.9–3.5× the REPL arms' cost and ~2× their p50 latency.

## OOLONG — 182 paired questions complete so far (of 350)

`trec_coarse` synthetic classify-then-count (1k–65k tokens).

| Arm | Correct (paired 182) | Accuracy (95% CI) | Spend | Latency p50 | Sub-calls |
|---|---|---|---|---|---|
| Whole document in context | 120 / 182 | 65.9% (59%–72%) | $1.75 | 4.9 s | 0 |
| Classic (flat string in REPL) | 148 / 182 | 81.3% (75%–86%) | $7.56 | 86.9 s | 95,848 |
| DocDB (350q × 3) | paused (0 / 350) | – | – | – | – |

- Paired Classic vs Whole document on the 182 shared items: **+15.4 percentage points** (95% CI +9%…+21%, $p < 0.001$, 32 vs 4 discordant pairs).
- Context-length decay for whole-document prompting across all 350 questions (`runs/public-full/oolong-strata.md`): 48/50 at 1k tokens → 40/50 at 2k → 33/50 at 4k → 27/50 at 8k–16k → 26/50 at 32k → 23/50 at 65k.
- Earlier 50-question DocDB run after the label-once fix (`docs/benchmarks/public-2026-10.md`): 36/50 at $2.90 and 895 sub-calls (down from $16.77 and 6,915 sub-calls under 3-vote classification).

## Offline trust-tier calibration finding (zero API spend)

Auditing 587 recorded DocDB answers across `runs/matters-bench/`, `runs/dense-hetero-arms/`, `runs/ts6-arms/`, `runs/public-arms/`, and `runs/public-full/financebench-docdb/` with `python -m rnsr.eval.tier_calibration` identified why historical trust tiers failed to separate right from wrong:

1. **Unrelated table warnings degraded entire filings:** 109 of 113 FinanceBench answers were capped at `medium` solely because 1–few decorative tables in a 175-table 10-K triggered corpus-level `health_grade = "degraded"` (`untrusted_tables`), even when the cited table was `trusted`.
2. **Batch-level pushback leakage & repaired nudges:** copying batch-level `pushbacks` onto clean sibling fields and capping resolved `completeness_pushback` / `certificate_nudge` / `negative_audit == "survived"` items downgraded answers whose miss rates were equal to or lower than unchallenged answers (`lift = 0.0–0.89`).
3. **Unchecked page-candidate taint:** prose quotes sharing a page with an unchecked table had `lift = 0.96` on FinanceBench and `0.0` on matters.

The redesigned `assign_tier()` in `rnsr/harness/evidence.py` fixes all three (see `docs/trust-tiers.md`).

## Resume commands (live API spend)

```bash
# Resume FinanceBench (DocDB repeats 2-3 + adaptive 'auto' arm) and OOLONG (classic + docdb + auto)
./runs/public-full/run_fb.sh
./runs/public-full/run_oolong.sh
rnsr eval -b financebench -s auto --repeat 3 --run-dir runs/public-full --corpus-cache runs/public-arms/corpora -c 4
# Re-judge with both providers under judge v4 and regenerate reports
./runs/public-full/score_all.sh financebench
./runs/public-full/score_all.sh oolong
```
