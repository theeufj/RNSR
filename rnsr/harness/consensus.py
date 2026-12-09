"""Multi-pass independent consensus voting and tiebreak resolution for batches."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from rnsr.answer_semantics import Resolution, comparison_key
from rnsr.harness.evidence import AnswerEvidence
from rnsr.obs import get_logger, log, metrics

if TYPE_CHECKING:
    from rnsr.harness.loop import BatchQueryResult, EnvSpec, QueryResult, RootRunner

_LOG = get_logger("harness.consensus")


@dataclass
class ConsensusAnswer:
    """One field's answer after independent passes voted on it."""

    value: str | None
    resolved_by: Resolution     # 'unanimous' | 'majority' | 'tiebreak' | 'unresolved'
    agreement: float            # share of passes that produced the chosen value
    votes: list[str | None] = field(default_factory=list)
    evidence: AnswerEvidence | None = None

    @property
    def contested(self) -> bool:
        return self.resolved_by in ("split", "tiebreak", "unresolved") or self.value is None

    @property
    def tier(self) -> str | None:
        return self.evidence.tier if self.evidence else None


@dataclass
class ConsensusBatchResult:
    answers: dict[str, ConsensusAnswer]
    pass_results: list[QueryResult] = field(default_factory=list)
    tiebreak_results: dict[str, QueryResult] = field(default_factory=dict)

    @property
    def contested_qids(self) -> list[str]:
        return [q for q, a in self.answers.items() if a.contested]


def vote_key(answer: str | None) -> str | None:
    """Comparison form for voting: two passes that wrote the same fact with
    different punctuation or casing must not read as a disagreement."""
    if answer is None:
        return None
    return comparison_key(answer) or None


async def run_batch_consensus_impl(
    runner: RootRunner,
    questions: list[tuple[str, str]],
    env: EnvSpec,
    *,
    run_dir: str | Path | None = None,
    query_id: str | None = None,
    passes: int = 2,
    tiebreak: bool = True,
) -> ConsensusBatchResult:
    """Answer a batch several times independently and vote per field."""
    passes = max(1, passes)
    qids = [qid for qid, _ in questions]
    base_id = query_id or uuid.uuid4().hex[:12]

    async def one_pass(n: int) -> BatchQueryResult:
        pass_runner = replace(
            runner,
            settings=replace(runner.settings, llm_seed=runner.settings.llm_seed + n),
        )
        return await pass_runner.run_batch(
            questions, env, run_dir=run_dir, query_id=f"{base_id}_p{n}"
        )

    pass_results = list(await asyncio.gather(*(one_pass(n) for n in range(passes))))

    answers: dict[str, ConsensusAnswer] = {}
    for qid in qids:
        votes = [pr.answers.get(qid) for pr in pass_results]
        tally: dict[str | None, int] = {}
        for vote in votes:
            key = vote_key(vote)
            if key is not None:
                tally[key] = tally.get(key, 0) + 1
        best_key, best_n = None, 0
        for key, n in tally.items():
            if n > best_n:
                best_key, best_n = key, n
        chosen = next((v for v in votes if vote_key(v) == best_key), None)
        agreement = best_n / passes
        if best_n == passes:
            resolved: Resolution = "unanimous"
        elif best_n * 2 > passes:
            resolved = "majority"
        else:
            resolved = "split"
        winner = next(
            (pr for pr in pass_results if vote_key(pr.answers.get(qid)) == best_key),
            None,
        )
        ev = winner.evidence.get(qid) if winner else None
        if ev is not None:
            ev = replace(ev, agreement=agreement, resolved_by=resolved, votes=votes)
        answers[qid] = ConsensusAnswer(
            value=chosen,
            resolved_by=resolved,
            agreement=agreement,
            votes=votes,
            evidence=ev,
        )

    contested = [qid for qid, a in answers.items() if a.contested]
    metrics().incr("consensus_fields", len(qids))
    metrics().incr("consensus_contested", len(contested))
    log(_LOG, logging.INFO, "consensus.voted", query_id=base_id,
        fields=len(qids), passes=passes, contested=contested)

    tiebreak_results: dict[str, QueryResult] = {}
    if contested and tiebreak:
        texts = dict(questions)

        async def settle(qid: str) -> tuple[str, QueryResult]:
            res = await runner.run(
                texts[qid], env, run_dir=run_dir, query_id=f"{base_id}_tb_{qid}"
            )
            return qid, res

        for qid, res in await asyncio.gather(*(settle(qid) for qid in contested)):
            tiebreak_results[qid] = res
            text = "" if res.answer is None else str(res.answer).strip()
            prior = answers[qid]
            tb_ev = res.evidence
            tb_resolved: Resolution = "tiebreak" if text else "unresolved"
            if tb_ev is not None:
                tb_ev = replace(
                    tb_ev,
                    agreement=prior.agreement,
                    resolved_by=tb_resolved,
                    votes=[*prior.votes, text or None],
                )
            answers[qid] = ConsensusAnswer(
                value=text or prior.value,
                resolved_by=tb_resolved,
                agreement=prior.agreement,
                votes=[*prior.votes, text or None],
                evidence=tb_ev or prior.evidence,
            )
        metrics().incr("consensus_tiebreaks", len(contested))

    return ConsensusBatchResult(
        answers=answers,
        pass_results=[pr.result for pr in pass_results],
        tiebreak_results=tiebreak_results,
    )
