"""Composable post-FINAL acceptance gates and typed loop state for RootRunner."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Literal

from rnsr.answer_semantics import coerce_batch
from rnsr.config import Settings
from rnsr.harness.budget import BudgetLedger
from rnsr.harness.claim_review import ReviewGate, repair_instruction
from rnsr.harness.negative_audit import audit_negatives
from rnsr.harness.trajectory import TrajectoryWriter
from rnsr.obs import get_logger, log, metrics

_LOG = get_logger("harness.gates")

_FIRST_NUMBER = re.compile(
    r"(?<![\w.])(?P<cur>[$€£]\s*)?(?P<neg>[-(])?(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)(?P<pct>\s*%)?"
)
_DERIVATION_CHECKS = {
    "source_bound_calculation",
    "source_bound_calculations",
    "classification_aggregate",
}


_NON_QUANTITY_SPANS = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*(?:19|20)\d{2})?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+(?:19|20)\d{2})?\b"
    r"|\b(?:fy\s*'?\d{2,4}|q[1-4](?:\s*'?\d{2,4})?)\b"
    r"|\b(?:10-[kq]|8-k|20-f|6-k|s-1|form\s+\d+[a-z-]*)\b"
    r"|\b(?:note|item|part|section|schedule|exhibit|table)\s+\d+[a-z]?\b",
    re.IGNORECASE,
)
_DOUBLE_NEG_POLARITY = re.compile(
    r"\b(?:decreased|declined|dropped|fell|reduced)\s+by\s+-\s*\d",
    re.IGNORECASE,
)


def _headline_number(answer: str) -> str | None:
    """Digits of the first quantity in an answer's opening sentence, skipping
    bare years ('FY2016', 'in 2022'), calendar dates ('Jan 28, 2023'), quarters,
    filing/section references ('10-K', 'Note 2'), and zero (an absence claim)."""
    head = re.split(r"(?<=[.;:])\s+(?=[A-Z])", answer.strip(), maxsplit=1)[0][:240]
    cleaned = _NON_QUANTITY_SPANS.sub(" ", head)
    plain = None
    for m in _FIRST_NUMBER.finditer(cleaned):
        num = m.group("num")
        strong = bool(m.group("cur") or m.group("pct") or "." in num or "," in num)
        if not strong and re.fullmatch(r"(19|20)\d\d", num):
            continue
        digits = num.replace(",", "")
        if not digits.strip("0."):
            return None
        if strong:
            return digits
        plain = plain or digits
    return plain


_EXACT_ABSENCE_PROMPT = re.compile(
    r"(?:answer|reply)\s+exactly:\s*(No such clause|Not answerable|NOT_FOUND)",
    re.IGNORECASE,
)
_HEDGED_ABSENCE = re.compile(
    r"\b(?:no\s+(?:express|pure|explicit|fixed|such)\s+[a-z -]{2,40}"
    r"|the\s+contract\s+has\s+no\s+[a-z -]{2,40}"
    r"|contains?\s+no\s+(?:pure|express|explicit|such)\s+[a-z -]{2,40}"
    r"|has\s+no\s+(?:transition|migration|at-will|fixed\s+quantity))\b",
    re.IGNORECASE,
)
_TANGENTIAL_PAD = re.compile(
    r"\b(?:closest\s+language|to\s+be\s+reviewed\s+by\s+a\s+lawyer|for\s+lawyer\s+review|"
    r"merit\s+lawyer\s+review|threshold-triggered\s+provisions|post-termination\s+obligations)\b",
    re.IGNORECASE,
)


def answer_form_gap(
    final: dict,
    qids: list[str] | None,
    *,
    questions: list[tuple[str, str]] | None = None,
) -> str | None:
    """Reject unambiguous answer-format defects before spending a review call:
    a raw pipe-delimited table row dumped as the entire answer, a
    double-negative polarity phrase ('decreased by -3.0'), or a hedged absence
    that concedes no clause exists yet lists tangential clauses."""
    value = final.get("value")
    qmap = dict(questions or [])
    items = ([(q, (value or {}).get(q)) for q in qids] if qids else [(None, value)])
    for qid, ans in items:
        if not isinstance(ans, str):
            continue
        text = ans.strip()
        label = f"field '{qid}'" if qid else "answer"
        if "\n" not in text and text.count(" | ") >= 2:
            return (
                f"{label} is a raw pipe-delimited table row ('{text[:80]}'); state the "
                "requested value cleanly in prose with its unit and scale (use scale_10 "
                "if converting thousands/millions/billions)."
            )
        if _DOUBLE_NEG_POLARITY.search(text):
            return (
                f"{label} uses a double-negative sign ('decreased/fell by -X'); write "
                "'changed by -X' or 'decreased by X' without repeating the minus sign."
            )
        qtext = qmap.get(qid, "") if qid is not None else (questions[0][1] if questions else "")
        m_abs = _EXACT_ABSENCE_PROMPT.search(qtext)
        if m_abs and len(text) > 80 and _HEDGED_ABSENCE.search(text) and _TANGENTIAL_PAD.search(text):
            token = m_abs.group(1)
            return (
                f"{label} concedes that no operative requested clause/fact exists yet appends "
                f"tangential provisions. If no operative clause exists, return ONLY '{token}.' "
                "with no 'closest language' list."
            )
    return None


def derived_without_certificate(final: dict, qids: list[str] | None) -> list[str]:
    """Fields whose headline quantity appears in no verified quotation and
    carries no parent certificate."""
    value, ver = final.get("value"), final.get("verification") or {}
    items = (
        [(q, (value or {}).get(q), ver.get(q) if isinstance(ver, dict) else None) for q in qids]
        if qids
        else [(None, value, ver)]
    )
    flagged = []
    for qid, answer, report in items:
        if not isinstance(answer, str) or not isinstance(report, dict):
            continue
        if report.get("check") in _DERIVATION_CHECKS:
            continue
        digits = _headline_number(answer)
        if digits is None:
            continue
        quotes = " ".join(
            [q.get("quote", "") for q in report.get("quotes") or [] if isinstance(q, dict)]
            + [v.get("observation", "") for v in report.get("views") or [] if isinstance(v, dict)]
        )
        if digits in re.sub(r"[^\d.]", "", quotes):
            continue
        flagged.append(qid or "answer")
    return flagged


def field_supported(record: dict) -> bool:
    return record.get("status") == "reviewed" and record.get("verdict") == "supported"


def review_halt_reason(s: Settings, rounds: int, stalls: int) -> str | None:
    """Why the review loop should stop resubmitting, or None to continue."""
    if s.claim_review_max_stalls and stalls >= s.claim_review_max_stalls:
        return "review_stalled"
    if s.claim_review_max_rounds and rounds >= s.claim_review_max_rounds:
        return "review_rounds_exhausted"
    return None


def batch_gap(final: dict, qids: list[str]) -> str | None:
    """Structural completeness for FINAL_BATCH: every qid answered."""
    answers = coerce_batch(final.get("value"))
    if answers is None:
        return (
            "the submitted value is not a dict of question id -> "
            "answer. Use FINAL_BATCH({...}) with every question id as a key."
        )
    missing = [q for q in qids if not str(answers.get(q, "") or "").strip()]
    if missing:
        return (
            f"no answer for question id(s): {', '.join(missing)}. "
            'Every id must be present (use "NOT_FOUND" only when '
            "the corpus truly lacks the answer)."
        )
    return None


@dataclass
class LoopState:
    """Explicit state carried across iterations of one root loop."""

    turns: list[tuple[str, str]] = field(default_factory=list)
    final: dict | None = None
    seen_candidates: dict[str, int] = field(default_factory=dict)
    observed_outputs: set[str] = field(default_factory=set)
    rungs_used: list[int] = field(default_factory=list)
    damped: bool = False
    completeness_checked: bool = False
    form_checked: bool = False
    negatives_audited: bool = False
    budget_warned: bool = False
    certificate_nudged: bool = False
    pushbacks: int = 0
    repaired_nudges: int = 0
    contested_reviews: int = 0
    contested_by_qid: dict[str, int] = field(default_factory=dict)
    review_rounds: int = 0
    review_stalls: int = 0
    negative_audit: str = "none"
    claim_gate: ReviewGate = field(default_factory=ReviewGate)


@dataclass
class GateDecision:
    action: Literal["pushback", "accept", "halt"]
    feedback: str = ""
    final: dict | None = None


def check_unseen_output_gate(
    cell, state: LoopState, ledger: BudgetLedger, trajectory: TrajectoryWriter,
    *, batch_qids: list[str] | None,
) -> GateDecision | None:
    """Deliver newly produced cell stdout before accepting a literal FINAL in the same cell."""
    unseen = bool(cell.stdout.strip()) and cell.stdout not in state.observed_outputs
    state.observed_outputs.add(cell.stdout)
    if cell.final is None or not unseen:
        return None
    fname = "FINAL_BATCH" if batch_qids else "FINAL"
    trajectory.event("final_observation_review", draft=cell.final.get("value"))
    remaining = ledger.remaining_wall_s()
    iters_left = ledger.remaining_root_iters()
    budget_detail = []
    if math.isfinite(remaining):
        budget_detail.append(f"~{max(0, int(remaining))}s")
    if iters_left is not None:
        budget_detail.append(f"{iters_left} iterations")
    budget_hint = (
        "Budget remaining: " + ", ".join(budget_detail) + "."
        if budget_detail
        else "No overall query time or iteration limit."
    )
    return GateDecision(
        action="pushback",
        feedback=(
            f"\n[harness] {fname} is pending review: this cell produced "
            "new output that you had not seen when writing its answer. "
            "Read the actual results above. Reconcile your draft with "
            "the returned evidence, counts and comparisons; comments "
            "and assumed results are not evidence. If output is "
            "truncated, print only the relevant result. Then submit "
            f"{fname} in a separate cell using the computed variables "
            f"where possible, without repeating the investigation. {budget_hint}"
        ),
    )


async def evaluate_final_gates(
    *,
    cell,
    state: LoopState,
    runner,
    question: str,
    query_id: str,
    env,
    ledger: BudgetLedger,
    trajectory: TrajectoryWriter,
    batch_questions: list[tuple[str, str]] | None,
    claim_review_active: bool,
) -> GateDecision:
    """Run the ordered acceptance gates on a candidate FINAL/FINAL_BATCH."""
    s = runner.settings
    batch_qids = [qid for qid, _ in batch_questions] if batch_questions else None
    fname = "FINAL_BATCH" if batch_qids else "FINAL"
    review_questions = batch_questions or [(query_id, question)]

    # Gate 1: Answer form + completeness + mechanical negative-answer audit
    gap = None
    if env.mode == "docdb" and not state.form_checked:
        gap = answer_form_gap(cell.final, batch_qids, questions=review_questions)
        if gap is not None:
            state.form_checked = True
    if gap is None and not state.completeness_checked:
        state.completeness_checked = True
        if batch_qids:
            gap = batch_gap(cell.final, batch_qids)
        else:
            gap = await runner._completeness_gap(question, cell.final, ledger)

    if gap is None and env.corpus_db and not state.negatives_audited:
        state.negatives_audited = True
        if batch_questions:
            gap = audit_negatives(cell.final, batch_questions, env.corpus_db, trajectory)
        else:
            wrapped = {
                "value": {query_id: cell.final.get("value")},
                "verification": {query_id: cell.final.get("verification") or {}},
            }
            gap = audit_negatives(wrapped, [(query_id, question)], env.corpus_db, trajectory)
        state.negative_audit = "flagged" if gap else "probed"
    elif gap is None and state.negative_audit == "flagged":
        state.negative_audit = "survived"

    if gap:
        state.pushbacks += 1
        state.repaired_nudges += 1
        trajectory.event("completeness_pushback", gap=gap)
        log(_LOG, logging.INFO, "final.pushback",
            query_id=query_id, batch_size=len(batch_qids or [query_id]))
        metrics().incr("final_pushbacks")
        return GateDecision(
            action="pushback",
            feedback=(
                f"\n[harness] {fname} not accepted yet — the "
                f"answer seems incomplete: {gap} Address this "
                f"and call {fname} again (or resubmit "
                "unchanged if you believe it is complete)."
            ),
        )

    # Gate 2: Certificate nudge for uncertified derived numbers
    if s.require_certificate_for_derived and env.mode == "docdb" and not state.certificate_nudged:
        derived = derived_without_certificate(cell.final, batch_qids)
        if derived:
            state.certificate_nudged = True
            state.pushbacks += 1
            state.repaired_nudges += 1
            trajectory.event("certificate_nudge", fields=derived)
            metrics().incr("certificate_nudges")
            return GateDecision(
                action="pushback",
                feedback=(
                    f"\n[harness] {fname} not accepted yet. These answers state a quantity "
                    f"that appears in no verified quotation and carries no parent certificate: "
                    f"{', '.join(derived)}. A computed value needs a derivation an auditor can "
                    "replay: bind it with aggregate(...)/source_number(...)+calculate(...) and "
                    f"submit via FINAL_CALC or {fname}(..., calcs={{...}}); if the value is read "
                    "directly from one source cell, quote that cell verbatim instead. Resubmit once."
                ),
            )

    # Gate 3: Semantic claim review (full DocDB, or selectively escalated in lean mode)
    run_review = claim_review_active and env.mode == "docdb"
    if not run_review and s.claim_review_enabled and env.mode == "lean":
        from rnsr.harness.routing import should_escalate_lean_review

        health_grade = ((env.manifest or {}).get("health") or {}).get("grade")
        if should_escalate_lean_review(
            cell.final, negative_audit=state.negative_audit,
            health_grade=health_grade, batch_qids=batch_qids,
        ):
            run_review = True
            trajectory.event("lean_review_escalated", negative_audit=state.negative_audit,
                             health_grade=health_grade)

    if run_review:
        from rnsr.harness.claim_requirements import DOMAIN_RUBRICS, extract_requirements

        playbook = getattr(env, "playbook", None)
        domain_rubrics = (
            getattr(playbook, "review_rubrics", None)
            if playbook is not None and getattr(playbook, "review_rubrics", None) is not None
            else None
        )
        contract_req_ids = {spec["requirement_id"] for _, spec in DOMAIN_RUBRICS["contracts"]}
        needs_strong_review = any(
            c["requirement_id"] in contract_req_ids
            for _, qtext in review_questions
            for c in extract_requirements(qtext, env.category_definitions, domain_rubrics=domain_rubrics)["checks"]
        )
        review_client = runner.root_client if needs_strong_review else runner.sub_client
        review_model = runner.root_model if needs_strong_review else runner.sub_model
        review = await state.claim_gate.check(
            cell.final, review_questions, batch=bool(batch_questions),
            client=review_client, model=review_model,
            adjudicator=runner.root_client, adjudicator_model=runner.root_model,
            ledger=ledger, category_definitions=env.category_definitions,
            seed=s.llm_seed, certificate_policy=s.claim_review_certificate_policy,
            domain_rubrics=domain_rubrics,
            negative_audit=state.negative_audit,
        )
        for event in review["events"]:
            trajectory.event("claim_review", **event)
        trajectory.event("claim_review_decision", supported=review["supported"],
                         fields=review["fields"], reply=review["reply"])
        if not review["supported"]:
            state.pushbacks += 1
            state.contested_reviews += 1
            state.review_rounds += 1
            open_fields = [
                (i, f) for i, f in enumerate(review["fields"]) if not field_supported(f)
            ]
            for idx, _ in open_fields:
                if idx < len(review_questions):
                    fqid = review_questions[idx][0]
                    state.contested_by_qid[fqid] = state.contested_by_qid.get(fqid, 0) + 1
            if open_fields and all(
                f.get("cached") and f.get("phase") == "adjudication" for _, f in open_fields
            ):
                state.review_stalls += 1
            halt = review_halt_reason(s, state.review_rounds, state.review_stalls)
            if halt is None:
                return GateDecision(
                    action="pushback",
                    feedback="\n" + repair_instruction(review, review_questions),
                )
            unresolved = [
                review_questions[i][0] for i, _ in open_fields if i < len(review_questions)
            ]
            trajectory.event("claim_review_halted", reason_code=halt,
                             rounds=state.review_rounds, stalls=state.review_stalls,
                             unresolved=unresolved)
            log(_LOG, logging.WARNING, "claim_review.halted",
                query_id=query_id, reason_code=halt, rounds=state.review_rounds,
                unresolved=len(unresolved))
            metrics().incr("claim_review_halts", reason=halt)
            return GateDecision(
                action="halt",
                final={
                    **cell.final,
                    "claim_review": {
                        "status": "partial",
                        "scope": "provided_verified_evidence_only",
                        "fields": review["fields"],
                        "reason_code": halt,
                        "rounds": state.review_rounds,
                        "unresolved": unresolved,
                    },
                },
            )
        return GateDecision(
            action="accept",
            final={
                **cell.final,
                "claim_review": {
                    "status": "supported",
                    "scope": "provided_verified_evidence_only",
                    "fields": review["fields"],
                },
            },
        )

    return GateDecision(action="accept", final=cell.final)
