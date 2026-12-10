# From Tree Navigation to Checked Answers: What Building RNSR Taught Us About Document Retrieval

Joshua Theeuf

Draft of 10 December 2026. Third paper in the series; the second is
`rnsr-docdb-2026-10.html`. Numbers in Sections 5 and 6 were recomputed from the
run records under `runs/` on 10 December 2026 unless a source is given.

> **Status.** Working draft. Items marked **[TODO]** need the author. The two
> experiments listed in Section 8.1 would change how Sections 5.5 and 5.6 read
> and should be run before submission.

## Abstract

In January 2026 we wrote a design for a document retrieval system, the
Recursive Neural-Symbolic Retriever (RNSR). It proposed that deep questions over
long, messy documents are best answered by reconstructing each document's
hierarchy, including for documents with no table of contents, and letting a
language model navigate that tree from inside a REPL. We built that system,
replaced it in July with a different one, and spent the rest of the year
measuring the replacement against the simplest alternatives we could construct.
This paper reports what the measurements say about the original design.

Three of its claims held. A model working in a REPL over a retained corpus is a
strong way to answer document questions; single-shot retrieval fails on
questions whose answer is a computation over a set; and the latency it predicted
(10 to 60 seconds) is what we see (medians of 23 to 37 seconds). The central
claim did not hold. We found no accuracy benefit from a precomputed document
hierarchy, and none from typed relational tables either: a controller given
clean text and a Python sandbox builds whatever structure a question needs. What
separated configurations was whether the documents could be read at all, and
what happened after an answer was drafted. Layout-aware ingestion decided the
first: an agent that cannot read a scan omits it without saying so. Checks
applied to the draft answer decided the second, and they are also where most of
our defects were.

On three public benchmarks, with the root model fixed, the current system beats
BM25, dense, and reranked retrieval by 18 to 41 percentage points and ties a
plain REPL agent on financial filings at about four times its cost. It scores
15 points above that agent on long contracts and 10 points above it on
multimodal PDFs, but those two results come from question sets we iterated on
and from runs in which our system used a stronger model for sub-calls. With
the sub-model matched, the margins are 6 and 7 points and not significant. We
report both, along with a trust signal that separated misses in one run and
failed to do so in the next, 16 benchmark questions lost to a file-extension
check, and the evaluation defects that each moved a headline number.

## 1 Introduction

The design document that started this project [D1] opens by describing an
"epistemological crisis" in retrieval-augmented generation. Its argument is that
chunking strips a document of its hierarchy, that meaning in legal and financial
documents is relational, and that retrieval should therefore become navigation:
build a tree of sections, let an agent descend it, and keep what it finds in
REPL variables. Where a document has no headings, the tree is to be inferred
from font-size histograms, recursive XY-cuts, a layout model, and semantic
boundary detection. The document's first recommendation is to "prioritize the
latent ingestion pipeline", because "the quality of the retrieval is strictly
bounded by the quality of the constructed tree".

We built it. The first commit is dated 24 January 2026, the same day as the
document's citations. Within months the README claimed 100% accuracy and zero
hallucinations on FinanceBench. On 2 July we deleted the code. The commit
message reads "Remove the tree-navigation architecture entirely".

This paper is about what replaced it and what eleven months of measurement say
about the original reasoning. It is written as a set of lessons because the
most useful results were negative, and because several of them concern how we
measured, not what we built. The earlier papers in this series describe the
architecture [P1] and a layer-by-layer comparison on generated matters [P2].
This one adds the December 2026 public-benchmark runs, compares against
conventional retrieval for the first time on those benchmarks, and sets the
whole record against the January design.

The contributions are:

1. A prediction-by-prediction audit of the January design against measurements
   (Section 6).
2. Paired comparisons of seven configurations on FinanceBench, CUAD-long, and
   MMLongBench-Doc with the root model held fixed (Section 5).
3. An account of the confounds in our own headline results, with the
   like-for-like numbers alongside (Sections 5.5 and 7).
4. A record of the evaluation defects that produced wrong numbers, and what
   caught each (Section 5.8).

## 2 The January design

The design [D1] combines three ideas.

**Recursive language models.** The prompt is an object in a REPL, not input to
the model. The model writes code to inspect it, calls itself on pieces, and
stores intermediate results in variables [3].

**Tree search over a document index.** Following PageIndex [E1], the document is
a tree whose nodes carry summaries. Retrieval is a walk from the root, choosing
children by reasoning about their summaries, which the design expected to be
both more accurate than vector similarity and more explainable, since the path
is an audit trail.

**Latent hierarchy.** Documents without headings get a synthetic tree: visual
analysis first (XY-cut, a layout model, font-size clustering), then embedding
breakpoints with LLM-written titles.

The proposed implementation used a layout parser, LlamaIndex index nodes with
summaries as the navigable skeleton, a LangGraph state machine, and Tree of
Thoughts prompting [T1]. Its comparison table predicted excellent handling of
documents without a table of contents, "maximum" explainability from the
execution trace, and high latency of 10 to 60 seconds per question, which it
judged acceptable for research tasks.

## 3 Three systems

**The tree navigator (January to June 2026).** The first system followed the
design and then grew: a skeleton index, Tree of Thoughts navigation, a knowledge
graph with entity and relationship extraction, cross-document disambiguation,
timeline extraction, and contradiction detection. Its README reported 100% on
FinanceBench against "~60%" for retrieval baselines. The head-to-head table
behind the comparison used four queries over one document; the history records a
10 of 10 result on a FinanceBench subset. **[TODO: confirm the sample size
behind the 100% claim from the deleted benchmark reports, or state that it is
not recoverable.]**

**DocDB-RLM (July to September 2026).** The rebuild's specification [D2] kept
the REPL and inverted the rest. Its third commitment is that "structure is an
accelerant, not a foundation": the system must work on raw text alone. Its
fourth forbids eviction: indexes, summaries, vectors, and tables are views over
fully retained text and never replacements for it. That rules out navigating by
summaries, which was the core of the January design. Ingestion became
deterministic and free of LLM calls: layout-aware parsing, tables into typed
SQLite relations with provenance, full-text search, and a machine-derived
manifest. Answers had to carry quotes that code could string-match against the
source.

**Checked answers (October to December 2026).** The October comparison [P2]
found that typed relations improved accuracy on none of four generated matters.
Work then moved to what happens after a draft answer exists: certificates that
bind a computed number to an exact set of source rows, a claim reviewer, an
audit that probes the corpus before accepting "not found", domain rubrics for
contract clauses, page rendering with a vision model for charts and figures,
and page-image embeddings to find the right page to render.

## 4 Method

**Arms.** All arms answer the same questions over the same ingested corpus
unless stated.

| Arm | What the model receives |
|---|---|
| Closed book | The question and the filing's name. No document. |
| BM25-RAG | Top 12 chunks by full-text rank, one answering call. |
| Vector-RAG | Top 12 chunks by `gemini-embedding-2` similarity, one call. |
| Rerank-RAG | Top 60 by full-text rank, scored by a sub-model, top 12 kept. |
| Whole document | The entire filing in the prompt. |
| Raw files (DCI-raw) | A REPL over the original files with no ingestion. |
| Classic | A REPL holding the ingested text as a string, after [3]. |
| DocDB | The full system: tables, search ladder, certificates, review, vision. |

**Benchmarks.** FinanceBench [21]: questions over SEC filings. CUAD-long: 80
questions over the four CUAD [22] contracts of at least 200,000 characters,
half asking for a clause that is present and half for one that is absent.
MMLongBench-Doc [M1]: 60 questions over six long PDFs, 15 each of text, table,
visual, and unanswerable.

**Models.** The root model is `claude-sonnet-5-5` in every arm. Sub-calls use
`claude-haiku-5-5` in the Classic, RAG, and October arms. The DocDB runs
reported as headline results use `claude-sonnet-5-5` for sub-calls, claim
review, and page vision as well. Section 5.5 gives DocDB results with
`claude-haiku-5-5` sub-calls.

**Scoring.** A strict scalar scorer, then a deterministic presentation
normaliser, then three passes of a `gemini-3.8-flash` judge with majority vote.
No judge call failed in the December scoring. FinanceBench uses a six-entry
overlay of accepted equivalents for golds whose stated form disagrees with the
dataset's own justification. For this paper the overlay was reapplied uniformly
to the stored answers of every FinanceBench arm.

**Statistics.** Exact McNemar tests on discordant pairs for arm comparisons;
two-sided Fisher exact tests for tier comparisons. No correction for multiple
comparisons has been applied. **[TODO: decide whether to correct; the retrieval
comparisons survive any reasonable correction, the Classic comparisons on
MMLongBench-Doc do not.]**

**Exclusions.** FinanceBench has 150 public questions. Twenty were skipped
because the filing URL no longer returns a PDF. Seventeen more were excluded
from every arm because ingestion produced no corpus: 16 over ten filings whose
cached file is a valid PDF with no `.pdf` suffix, which the extension-based
dispatcher rejected, and one blocked by a corpus-health threshold. All
FinanceBench rates below are over the remaining 113.

## 5 What we learnt

### 5.1 A controller in a REPL builds its own structure

The January design assumed the agent needs a map. The July specification
demoted the map to an optimisation. The measurements go further: we have not
found a question class where a precomputed hierarchy or typed relation improved
accuracy over the same text in a REPL.

On four generated matters in October, from eleven thousand to six hundred
thousand tokens, the REPL arms were indistinguishable on accuracy inside a
context window, and beyond it "every REPL arm answers [the aggregation
questions], with or without tables, because the controller builds its own
structure from text" [P2]. On the hardest of those, 565 documents with 15
aggregation questions, Classic answered all 15 by writing parsers.

FinanceBench says the same on real filings (Table 1). Classic scored 94, 96,
and 96 of 113 across three repeats; DocDB scored 93. Classic is level with or
ahead of DocDB on every repeat, at a quarter of the cost.

**Table 1. FinanceBench, 113 questions.** Six-entry overlay applied to every
arm. Costs are totals for the 113 questions.

| Arm | Correct | Cost | Median latency |
|---|---:|---:|---:|
| Closed book | 46 (40.7%) | $0.29 | 3.6 s |
| BM25-RAG | 47 (41.6%) | $1.60 | 3.8 s |
| Rerank-RAG | 66 (58.4%) | $1.99 | 121 s |
| Whole document | 90 (79.6%) | $42.48 first pass | 6.5 s |
| Classic, three repeats | 94, 96, 96 (83.2–85.0%) | $2.51–2.74 | 12 s |
| DocDB | 93 (82.3%) | $11.02 | 23 s |

The baseline arms other than RAG are answers produced on 22 October under
package 1.0.0a7 and re-judged in December; DocDB is the 9 December system.
DocDB against Classic: 3 to 4 discordant pairs each way on the first repeat
($p = 1.00$), 1 against 4 on the others ($p = 0.38$).

External evidence points the same way for tree navigation specifically. An
independent study ran the PageIndex SDK against dense and hybrid retrieval on 46
FinanceBench questions with one answering model: 40, 37, and 36 correct, with
exact McNemar $p = 0.25$ and $0.125$, at forty times the cost per question
[E2]. The tree helped a little, not significantly, and was expensive at query
time because each step resends it. We have not run PageIndex ourselves.

We do not conclude that hierarchy is useless. It is the parent heading that
tells a reviewer which period or segment a table column refers to, and we pass
exactly that to our claim reviewer. The claim that failed is that the hierarchy
must be built first and navigated. A controller that can search, read, and
write code recovers local structure when it needs it.

### 5.2 Single-shot retrieval fails for structural reasons

Top-k retrieval followed by one answering call lost to DocDB by 18 to 41 points
on every benchmark (Tables 1 to 3; every paired $p < 0.02$). Three
observations explain more than the totals do.

First, on FinanceBench BM25-RAG scored 47 of 113 and the closed-book arm, which
sees no document, scored 46. Lexical retrieval with twelve chunks added nothing
to what the model already recalled about these public filings. Any FinanceBench
score should be read against that 41% floor.

Second, the failure is not mainly one of ranking. On the generated matters in
July, dense retrieval missed all nine aggregation questions across three seeds
while scoring perfectly on everything else, and a reranker over a wider pool
changed nothing: "39 invoices cannot occupy 12 excerpt slots regardless of
ranking quality" [H1]. A graph-based index raised the total and still missed
six aggregations of nine. On CUAD-long, BM25 found the clause in 8 of 40
extraction questions, the reranker in 15, dense retrieval in 20, and the REPL
arms in 30 and 33.

Third, retrieval is good at one thing the agents are not. Asked for a clause
that is absent, BM25 and dense retrieval were right 25 times in 40 and Classic
20. A system that retrieves nothing says "not found"; an agent that can read the
whole contract finds boilerplate and reports it as the clause. The same pattern
appears on unanswerable MMLongBench-Doc questions, where BM25 and the reranker
scored 14 of 15 against 12 for both REPL arms.

Retrieval is also not uniformly fast. Our reranker arm made 25 to 55 sub-model
calls per question and had a median latency of 58 to 121 seconds, slower than
DocDB on every benchmark.

### 5.3 What cannot be read is silently omitted

The January design was right to prioritise ingestion and wrong about why. It
wanted layout analysis in order to build a tree. Layout analysis mattered
because it determines whether content reaches the model at all.

On the 565-document matter, which includes 34 scanned invoices, a REPL over the
raw files scored 30 of 38 against 37 for the same REPL over ingested text.
Seven of its eight misses were confident wrong aggregates over invoices it
could not read [B2]. Nothing in its answers indicated that pages had gone
unread. On
MMLongBench-Doc the raw-files arm scored 0 of 15 on visual questions and 25 of
60 overall, against 35 for Classic over layout-aware ingestion.

Our own harness showed the same failure. Sixteen FinanceBench questions never
ran because ten valid PDFs were cached without a file extension and the
dispatcher chose parsers by suffix. The run reported them as errors and the
benchmark tables reported 113 questions. The cases were visible in an error log
and absent from every summary, which is the behaviour we criticise in the
raw-files arm. Counting all 17 uningested questions as misses, DocDB's
FinanceBench score is 93 of 130, or 71.5%.

### 5.4 Structure buys auditability, and auditability has a price

If typed tables do not improve accuracy, what are they for? The October paper's
answer stands: they make a computed answer checkable. An aggregate certificate
binds a sum or count to an exact, revalidated set of source rows, and the parent
process recomputes the arithmetic. In October DocDB was the only arm with
parent-verified citations (112 of 113 FinanceBench answers) and replayable
derivations (22 of 37 numeric answers) [B1].

The price on the December runs follows from Tables 1 to 3. DocDB costs 2.0
times Classic on CUAD-long, 3.1 on MMLongBench-Doc, and 4.0 to 4.4 on
FinanceBench, and 5 to 9 times single-shot retrieval. Its median latency is 23
to 37 seconds against 12 to 21 for Classic.

Whether that is worth paying depends on who reads the answer. We also could not
show that a cheaper routed mode recovers the cost. With adaptive routing, which
sends simple lookups to a lean loop, FinanceBench scored 88 of 113 at $9.67
against 93 at $11.02 ($p = 0.18$): 12% cheaper and five answers worse, neither
difference established.

A caveat on the whole-document arm. Its first pass over FinanceBench cost
$42.48; the two repeats run immediately afterwards cost $2.13 and $2.72, which
we attribute to provider prompt caching and have not otherwise verified. The
per-question cost of prompting with a whole filing therefore depends heavily on
whether the same filing is asked about again soon.

### 5.5 Where checking the answer raised accuracy

Two December changes moved accuracy and not just auditability.

**Absence.** On CUAD-long, DocDB's first December run scored 51 of 80, level
with Classic at 50. Two revisions followed: clause-specific falsification
rubrics with an audit that probes the whole corpus before accepting an absence,
then rejection of hedged absences ("no such clause, but see the closest
language"). The third configuration scored 62 (Table 2). The gain is
concentrated where Section 5.2 predicts: absent-clause accuracy went from 22 to
29 of 40, against 20 for Classic.

**Table 2. CUAD-long, 80 questions.**

| Arm | Correct | Present (40) | Absent (40) | Cost | McNemar vs DocDB |
|---|---:|---:|---:|---:|---|
| Rerank-RAG | 32 (40.0%) | 15 | 17 | $1.51 | $p < 0.0001$ |
| BM25-RAG | 33 (41.2%) | 8 | 25 | $1.12 | $p < 0.0001$ |
| Vector-RAG | 45 (56.2%) | 20 | 25 | $1.61 | 20 vs 3, $p = 0.0005$ |
| Classic | 50 (62.5%) | 30 | 20 | $4.16 | 14 vs 2, $p = 0.0042$ |
| DocDB, first run (Haiku sub-calls) | 51 (63.8%) | 29 | 22 | $6.53 | |
| DocDB, second run (Haiku sub-calls) | 55 (68.8%) | 31 | 24 | $7.39 | |
| DocDB, third run (Sonnet sub-calls) | 62 (77.5%) | 33 | 29 | $8.22 | |

**Vision.** On MMLongBench-Doc the first December run scored 33 of 60, below
Classic's 35, with 2 of 15 visual questions right. Rendering pages for a vision
model, then a two-stage pass that triages many pages cheaply before zooming at
high resolution, brought the total to 41 and visual to 6 (Table 3). Adding
page-image embeddings to choose which pages to render scored 40 while cutting
vision calls from 345 to 196 **[TODO: confirm call counts from trajectories;
taken from the README]**.

**Table 3. MMLongBench-Doc, 60 questions (15 per class).**

| Arm | Correct | Text | Table | Visual | Unanswerable | Cost | McNemar vs DocDB |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw files | 25 (41.7%) | 7 | 6 | 0 | 12 | $1.25 | 19 vs 3, $p = 0.0009$ |
| Vector-RAG | 25 (41.7%) | 7 | 7 | 2 | 9 | $0.58 | 17 vs 1, $p = 0.0001$ |
| BM25-RAG | 29 (48.3%) | 8 | 6 | 1 | 14 | $0.48 | 15 vs 3, $p = 0.0075$ |
| Rerank-RAG | 30 (50.0%) | 8 | 5 | 3 | 14 | $0.56 | 15 vs 4, $p = 0.019$ |
| Classic | 35 (58.3%) | 12 | 8 | 3 | 12 | $1.38 | 7 vs 1, $p = 0.070$ |
| DocDB, first run (Haiku) | 33 (55.0%) | 11 | 7 | 2 | 13 | $3.68 | |
| DocDB, second run (Haiku) | 39 (65.0%) | 14 | 8 | 5 | 12 | $3.60 | |
| DocDB, fourth run (Sonnet) | 41 (68.3%) | 14 | 9 | 6 | 12 | $4.22 | |
| DocDB, fifth run, page embeddings (Sonnet) | 40 (66.7%) | 14 | 8 | 6 | 12 | $4.64 | |

The third run finished 57 of 60 questions (37 correct) and is omitted.

These results need two qualifications, and we think they matter as much as the
results.

*The question sets were used for development.* DocDB ran three times on the 80
CUAD-long questions and five times on the 60 MMLongBench-Doc questions, with
changes between runs informed by the misses. The contract rubrics name clause
categories that appear in CUAD. Classic ran once. By the rule in our own
evaluation protocol, these are development-fixture results, and a gain measured
on the questions used to produce it overstates what a new set would show.

*The sub-model differed.* The best DocDB runs used the root model for
sub-calls, review, and vision. Classic used the smaller model for sub-calls,
though it makes only about one per question. With the sub-model matched, DocDB's
margin over Classic is 55 against 50 on CUAD-long (8 vs 3 discordant,
$p = 0.23$) and 39 against 35 on MMLongBench-Doc (7 vs 3, $p = 0.34$). Between
those runs and the headline runs both the code and the sub-model changed, so we
cannot say how much of the remaining gain is due to each.

What we can say is narrower than "DocDB beats a plain agent". On these question
sets, checks aimed at absence and at visual content moved DocDB from parity or
below to 6 to 7 points above Classic with the sub-model matched, and to 10 to
15 points above with a stronger reviewer. The direction is consistent and the
mechanism matches the per-class breakdown. The size of the effect on unseen
questions is not known.

### 5.6 A trust signal has to replicate

Every DocDB answer carries a tier: `high` or `medium` (signed off) or `low`
(review advised). A tier is useful if `low` answers are wrong more often.

On one December FinanceBench run they were: 87 of 104 signed-off answers
correct against 4 of 9 `low` ($p = 0.013$). That figure went into the README.
The next run, with a stronger sub-model, scored higher overall and the
separation was gone.

**Table 4. Trust-tier separation on the headline runs.**

| Benchmark | Signed-off correct | `low` correct | Fisher $p$ |
|---|---:|---:|---:|
| FinanceBench | 89 / 108 (82.4%) | 4 / 5 (80.0%) | 1.00 |
| MMLongBench-Doc | 39 / 55 (70.9%) | 2 / 5 (40.0%) | 0.31 |
| CUAD-long | 49 / 65 (75.4%) | 13 / 15 (86.7%) | 0.50 |

On CUAD-long the signal points the wrong way, and did so significantly in the
first run (34 of 61 against 17 of 19, $p = 0.007$). `high` is the least
accurate tier there, at 24 of 37, and ten of DocDB's eleven absent-clause
misses were signed off. The system is most confident where it is wrong about
absence, because a confident false positive arrives with a real quote that
passes every mechanical check.

Across five FinanceBench configurations in December, one showed separation. We
reported the one. The October paper said that "calibration remains a
requirement, not a result"; that is still the position, and the tier should not
be presented as a measure of correctness.

### 5.7 Checks fail in their own ways

Each verification layer we added introduced a failure that the unverified
system could not have.

- **Review that does not terminate.** Two trajectories a month apart, on
  different model generations, spent their budgets resubmitting drafts to the
  reviewer. One attempt cost $181.29 for 120 final answers; the bounded rerun
  cost $34.33 for all 286 [B2].
- **A reviewer that refuses correct work.** Told to check support, the reviewer
  rejected certified totals whose arithmetic the parent had already recomputed.
  It had to be told that inputs and arithmetic were not its to doubt.
- **Proofs too large to review.** A derivation over 454 source records came to
  317,000 characters, exceeded the prompt limit, and was dropped, so the field
  could never be judged.
- **Population drift.** In September, correct labels and correct arithmetic
  produced a wrong answer because a repair step changed which rows were being
  counted [P1].
- **A certificate that swallowed the sentence.** In December a change to the
  final-answer call returned the bare certified number and discarded the
  wording. Thirty-three FinanceBench answers lost their sentence; yes/no
  questions were answered "1.5671".
- **Absence checks that inverted the tier.** Before the corpus-wide probe, the
  reviewer rejected correct "not found" answers three times and pushed them to
  `low`.

The common thread is the one drawn in [P2]: checks compose only when source
identity, the population in question, and the interpretation stay aligned, and
a reviewer built for one kind of evidence will refuse another until its contract
says otherwise.

### 5.8 The instrument failed before the system did

We spent more of the year correcting measurements than we expected, and each
correction moved a number we had already published.

- **Tiny samples.** The first system's head-to-head comparison rested on four
  queries. The go/no-go gate for the rebuild was 8 of 9 against 7 of 9.
- **A lenient scorer.** The July FinanceBench figure of 88.6% used a scorer
  that could accept mismatched units, opposite polarity, and the first number in
  a prose answer. Under the strict scorer the October system scored 88 of 113
  (91 with the later six-entry overlay).
- **A truncated judge.** In October the judge's reply budget was 400 tokens,
  which a reasoning model also spends on hidden reasoning. About one judged row
  in five was cut off before its verdict and counted as wrong, deflating every
  arm by 10 to 19 rows. Those totals were withdrawn.
- **Gold answers.** Six FinanceBench golds disagree in form with the dataset's
  own justification and are handled by the overlay. A separate adjudication of
  the questions every arm missed sets aside twelve as disputed or resting on an
  unstated convention; on the remaining 101 DocDB scores 92. That subset was
  chosen by us and has not been independently reviewed.
- **Silent exclusions.** Section 5.3.
- **Controls that drifted.** Section 5.5. The comparison was described as
  holding the answering model constant when the sub-model differed.
- **External numbers presented as comparisons.** A December summary said DocDB
  "matches PageIndex at a third of the cost", setting our score on a
  self-adjudicated subset under one model against a published 46-question
  result under another. It also described PageIndex as expensive to index when
  its own source reports about $2 for 2,690 pages [E2]. Another of its sources
  reports 91% on the full FinanceBench set at about two cents a question with
  quote-checked sources [E3], which we have not reproduced but which does not
  support a claim that only our system produces checkable answers.

The corrections ran in both directions. The lenient scorer and small samples
flattered the system; the truncated judge penalised it.

## 6 The January design, audited

| January prediction [D1] | What we measured | Verdict |
|---|---|---|
| A REPL with variables lets a model work beyond its context window. | Classic, which is that idea alone, ties or beats every other arm on FinanceBench and answers all 15 aggregations on a 565-document matter. | Held. It was the strongest idea in the design. |
| Retrieval must navigate a document tree; quality is "strictly bounded by the quality of the constructed tree". | No accuracy benefit from precomputed hierarchy or typed tables on any corpus. Tree navigation was removed in July. | Did not hold. |
| Documents without headings need a synthetic hierarchy. | The controller reads headingless text directly. Scans and figures, not missing headings, were the binding constraint. | Did not hold. The real constraint was legibility. |
| Layout analysis is the highest-return investment. | Layout-aware ingestion was worth seven questions of 38 where scans were present and ten of 60 on multimodal PDFs. | Held, for a different reason. |
| Navigate by node summaries to save context. | The rebuild forbids replacing source text with summaries; needles look unimportant until queried [D2]. | Reversed. |
| The traversal path is the audit trail. | A path shows where the model looked, not that the answer is supported. Auditors needed quotes matched to source and replayable arithmetic. | Insufficient. |
| Vector search is useful as a shortcut inside the agent. | Kept as the last rung of the search ladder and for page images. Rarely decisive for text. | Held, as a minor component. |
| Tree of Thoughts and a graph-based agent framework are needed for control flow. | A single loop with budgets, gates, and a persistent sandbox sufficed. | Not needed. |
| Latency of 10 to 60 seconds, acceptable for research. | Medians of 23 to 37 seconds; 95th percentiles of 56 to 77 seconds. | Held. |
| Vector RAG is adequate for factoid questions. | Retrieval aced a retrieval-friendly matter at a thirtieth of the cost, and failed aggregation, override, and long-contract extraction. | Held. |

The design was right about the engine and wrong about the map. Its error is an
understandable one: it reasoned from how a person uses a long document, by its
contents page, to what a model needs. A model that can run a regular expression
over the whole corpus in milliseconds does not need a contents page to find a
clause. It needs the clause to be in the text, and it needs something to stop
it when the clause it found is not the one that was asked about.

## 7 Threats to validity

- **Development-set results.** CUAD-long and MMLongBench-Doc as used here are
  not held out (Section 5.5). FinanceBench was also rerun five times in
  December.
- **Sub-model confound.** Headline DocDB runs used a stronger sub-model than
  the baselines (Section 5.5).
- **Mixed code dates.** FinanceBench baselines are October answers re-judged.
- **Small samples.** 60 and 80 questions over six documents and four contracts.
  Per-class cells have 15 or 40 items.
- **One judge.** A single judge model decides most prose answers. An
  independent human adjudication has not been done.
- **One model family, one author, single passes** for most configurations.
- **Saturated safety benchmark.** Both REPL arms score 40 of 40 on the
  poisoned-matter suite, so it does not discriminate between them.
- **Baseline strength.** The retrieval arms are our own implementations with
  fixed chunking and top-12 context. A tuned hybrid pipeline would likely do
  better; the aggregation and absence failures are structural and would remain.
- **Excluded questions.** 37 of 150 FinanceBench questions were not evaluated.
- **Public benchmarks are partly memorised.** The closed-book arm scores 41%.

## 8 What we would do next

### 8.1 Before claiming an advantage over a plain agent

1. Run Classic with the root model for sub-calls on CUAD-long and
   MMLongBench-Doc, so the comparison in Tables 2 and 3 is matched.
2. Freeze the configuration and evaluate once on unseen questions: a fresh
   stratified MMLongBench-Doc sample and CUAD contracts or clause categories
   not used so far.

### 8.2 Open questions

- Does the absence audit generalise beyond the clause categories its rubric
  names?
- Can a tier be defined that separates misses on two consecutive runs? The
  evidence suggests the informative signal for absence is not the one we
  compute.
- Fix the extension-based dispatch and rerun the 16 dropped FinanceBench
  questions.
- Run PageIndex and a page-image retrieval pipeline as arms under this
  protocol, so that those comparisons are measured.
- Visual questions remain the weakest class at 6 of 15.

## 9 Conclusion

We set out to build a system that understands document structure and found
that structure was not what our measurements rewarded. A model in a REPL over
retained text was the strongest cheap configuration all year, and it is the one
idea from the January design that needed no revision. What improved on it was
making more of the corpus legible, and checking drafted answers for the two
errors a capable agent makes with confidence: reporting something that is not
there, and overlooking something that is only in a picture. Those checks cost
two to four times as much as the plain agent, produced several new failure
modes of their own, and
on the evidence so far yield a margin over the plain agent that is consistent
in direction and not yet established in size.

The lesson we would pass on is about method. Almost every claim we later
withdrew was reported from a single run, a small sample, or a comparison whose
controls we had not checked, and each was corrected by reading the run records
again. A design document can be wrong about architecture and a project can
still recover. It recovers more slowly from numbers it trusts and should not.

## Artifact and reproducibility statement

Source: https://github.com/theeufj/RNSR. The December runs were produced at
commits `aec8da4` (Classic and first DocDB runs), `83cda00`, `c3fb62f`,
`34cbab4`, and `973319d`, package 1.0.0rc1; the FinanceBench baseline arms at
`a504113`, package 1.0.0a7. Each run directory carries a manifest binding
dataset, models, settings, and code. Run directories contain document content
and are not published. **[TODO: decide what to release: per-question
correctness vectors would let readers recompute every test in this paper
without the documents.]**

## References

Entries [1], [3], [9], [18], [21], and [22] are carried over from [P2]. The
remaining external entries were added from memory for this draft and must be
checked against the sources before submission.

- [D1] *Recursive Neural-Symbolic Architectures for Deep Content Retrieval:
  Synergizing Recursive Language Models, Latent Hierarchical Indexing, and
  Reasoning-Based Search.* Design report, January 2026.
  `Research/Hybrid Document Retrieval System Design.pdf`.
- [D2] *Design Specification — DocDB-RLM*, version 0.2, July 2026.
  `docdb-rlm-design-spec.md`.
- [P1] J. Theeuf. 2026. *RNSR DocDB and Programmable Context Management for
  Language Models.* First version, 30 September 2026.
- [P2] J. Theeuf. 2026. *RNSR DocDB: What a Relational Document Environment
  Buys a Language-Model Controller, Measured by Layer.* 22 October 2026.
  `docs/paper/rnsr-docdb-2026-10.html`.
- [H1] RNSR benchmark history, archived 1 October 2026.
  `docs/benchmark-history.md`.
- [B1] Public benchmarks, full multi-repeat protocol, October 2026.
  `docs/benchmarks/public-full-2026-10.md`.
- [B2] Matter benchmarks, October 2026. `docs/benchmarks/matters-2026-10.md`.
- [E1] VectifyAI. PageIndex. https://github.com/VectifyAI/PageIndex.
- [E2] G. Santana. 2026. PageIndex vs. vector RAG benchmark.
  https://gsantana.dev/en-us/blog/pageindex-vs-vector-rag-benchmark/.
  Accessed 10 December 2026.
- [E3] VectoGrid. 2026. FinanceBench results.
  https://vectogrid.com/financebench/. Accessed 10 December 2026.
- [M1] Y. Ma et al. 2024. MMLongBench-Doc: Benchmarking Long-context Document
  Understanding with Visualizations. arXiv:2407.01523. **[verify]**
- [T1] S. Yao et al. 2023. Tree of Thoughts: Deliberate Problem Solving with
  Large Language Models. arXiv:2305.10601. **[verify]**
- [1] P. Lewis et al. 2020. Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks. NeurIPS 33.
- [3] A. L. Zhang, T. Kraska, O. Khattab. 2025. Recursive Language Models.
  arXiv:2512.24601.
- [9] A. Bertsch et al. 2025. Oolong: Evaluating Long Context Reasoning and
  Aggregation Capabilities. arXiv:2511.02817.
- [18] Z. Li et al. 2026. Beyond Semantic Similarity: Rethinking Retrieval for
  Agentic Search via Direct Corpus Interaction. arXiv:2605.05242.
- [21] P. Islam et al. 2023. FinanceBench: A New Benchmark for Financial
  Question Answering. arXiv:2311.11944.
- [22] D. Hendrycks et al. 2021. CUAD: An Expert-Annotated NLP Dataset for
  Legal Contract Review. arXiv:2103.06268.
