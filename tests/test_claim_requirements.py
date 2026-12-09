"""Counterfactual controls for question-derived checks and explicit adjudication."""
import copy
import json

import pytest

from rnsr.harness.budget import BudgetLedger
from rnsr.harness.claim_requirements import extract_requirements
from rnsr.harness.claim_review import ReviewGate, _parse_reply, review_final
from rnsr.llm.mock import MockLLM

CASES = [
    ("Does this contract impose price restrictions?", "actual_price_constraint",
     "Retailer shall not resell the goods for less than ten dollars per unit.",
     "Yes, the clause imposes a minimum resale price."),
    ("Does this contract contain an exclusive dealing commitment?", "exclusive_counterparty_commitment",
     "Customer must purchase its entire requirement for the service exclusively from Provider.",
     "Yes, Customer must source all requirements exclusively from Provider."),
    ("Does this contract grant an unlimited usage licence?", "affirmative_unlimited_usage_grant",
     "Licensee may install unlimited copies for any number of users during the two-year term.",
     "Yes, unlimited installations and users are permitted during the stated term."),
    ("Did payroll expense as a share of revenue increase or decrease in FY2025?", "requested_direction",
     "Fiscal 2025: payroll deleverage increased payroll expense as a share of sales.",
     "Payroll expense increased as a share of sales."),
]


def final(answer, quote):
    return {"value": answer, "verification": {"passed": True, "check": "lexical_source_match",
        "quotes": [{"quote": quote, "matched": True, "doc_id": "source", "char_start": 0,
                    "char_end": len(quote), "source_context": {"text": quote, "heading_paths": []}}]}}


class ChecklistReviewer(MockLLM):
    """Supply explicit review decisions; these unit tests do not simulate semantic accuracy."""
    def _resolve(self, prompt):
        fields = json.loads(prompt)["fields"]
        return json.dumps({"reviews": [{"field_id": f["field_id"], "verdict": "supported",
            "evidence_ids": [f["evidence"][0]["evidence_id"]], "reason": "The explicit source establishes the property.",
            "requirement_checks": [{"requirement_id": c["requirement_id"], "status": "met",
                "evidence_ids": [f["evidence"][0]["evidence_id"]], "reason": "The quoted obligation or direction meets this condition."}
                for c in f["requirements"]["checks"]]} for f in fields]})


@pytest.mark.parametrize("question,criterion,quote,answer", CASES)
async def test_affirmative_counterfactual_controls_remain_reviewable(question, criterion, quote, answer):
    sub = ChecklistReviewer()
    result = await review_final(final(answer, quote), [("new-control", question)], batch=False,
                                client=sub, model="sub", ledger=BudgetLedger())
    assert result["fields"][0]["verdict"] == "supported"
    assert criterion in result["fields"][0]["requirements_met"]
    request = json.loads(sub.calls[0]["prompt"])["fields"][0]
    assert request["question"] == question and request["answer"] == answer
    assert any(c["requirement_id"] == criterion for c in request["requirements"]["checks"])
    if criterion == "requested_direction":
        assert request["requirements"]["answer_form"] == "direction"
        assert request["requirements"]["requested_years"] == ["2025"]
        assert request["requirements"]["requested_period_scope"] == "fiscal_year"
        assert request["evidence"][0]["quote"] == quote  # no exact dollar amounts/proof invented


@pytest.mark.parametrize("question,criterion,quote,answer", CASES)
def test_unqualified_supported_vote_cannot_bypass_explicit_requirements(question, criterion, quote, answer):
    fields = [{"field_id": "f0", "evidence": [{"evidence_id": "f0q0m0", "quote": quote}],
               "requirements": extract_requirements(question)}]
    row = {"field_id": "f0", "verdict": "supported", "evidence_ids": ["f0q0m0"],
           "reason": "It is related to the requested topic."}
    result, reasons = _parse_reply(json.dumps({"reviews": [row]}), fields)
    assert result["f0"]["verdict"] == "insufficient"
    assert result["f0"]["reason_code"] == "unresolved_task_requirements"
    assert criterion in reasons["f0"]


def test_direction_is_not_confused_with_request_for_magnitude():
    direction = extract_requirements("Did the tax expense percentage increase or decrease in fiscal 2026?")
    amount = extract_requirements("By how much did the tax expense percentage increase or decrease in fiscal 2026?")
    assert direction["answer_form"] == "direction"
    assert amount["answer_form"] == "quantity_or_calculation"
    assert not any(c["requirement_id"] == "requested_direction" for c in amount["checks"])
    assert extract_requirements("Did costs increase or decrease in Q2 2026?")["requested_period_scope"] == "quarter"


@pytest.mark.parametrize("question,excluded,required", [
    ("Price restrictions?", "royalty/fee valuation basis", "actual price"),
    ("Exclusive dealing commitment?", "pool of suppliers", "exclusive counterparty"),
    ("Unlimited usage license?", "absence of an express cap", "affirmative"),
    ("Did costs increase or decrease in FY2026?", "exact amounts", "direction"),
])
def test_generic_requirement_distinctions_preserve_requested_property(question, excluded, required):
    criteria = json.dumps(extract_requirements(question)).lower()
    assert excluded in criteria and required in criteria


def adjudication_field():
    return {"field_id": "f0", "evidence": [{"evidence_id": "f0q0m0",
        "quote": "The licence permits unlimited installations during the term."}],
        "prior_objection": {"objection_id": "objection-hash", "verdict": "insufficient",
                            "reason": "A fee exemption alone does not establish unlimited installations."}}


def supported_adjudication():
    return {"field_id": "f0", "verdict": "supported", "evidence_ids": ["f0q0m0"],
            "reason": "The actual source explicitly grants unlimited installations.",
            "objection_resolution": {"objection_id": "objection-hash", "resolved": True,
                "evidence_ids": ["f0q0m0"], "source_quotes": [{"evidence_id": "f0q0m0",
                    "quote": "permits unlimited installations"}],
                "explanation": "This is an affirmative usage grant, so it resolves the concern about relying solely on a fee exemption."}}


def test_specific_source_cited_resolution_can_clear_false_objection():
    outcomes, reasons = _parse_reply(json.dumps({"reviews": [supported_adjudication()]}), [adjudication_field()])
    assert outcomes["f0"]["verdict"] == "supported" and outcomes["f0"]["objection_resolved"]
    assert "affirmative usage grant" in reasons["f0"]


@pytest.mark.parametrize("alter", [
    lambda row: row.pop("objection_resolution"),
    lambda row: row["objection_resolution"].update(objection_id="different objection"),
    lambda row: row["objection_resolution"].update(resolved=False),
    lambda row: row["objection_resolution"].update(source_quotes=[]),
    lambda row: row["objection_resolution"].update(explanation=""),
    lambda row: row["objection_resolution"]["source_quotes"][0].update(quote="invented unlimited rights"),
    lambda row: row["objection_resolution"]["source_quotes"][0].update(evidence_id="another-field"),
])
def test_blind_second_vote_or_invented_resolution_stays_unresolved(alter):
    row = supported_adjudication()
    alter(row)
    result, reasons = _parse_reply(json.dumps({"reviews": [row]}), [adjudication_field()])
    assert result["f0"]["verdict"] == "insufficient"
    assert result["f0"]["reason_code"] == "unresolved_reviewer_disagreement"
    assert "fee exemption alone" in reasons["f0"]


async def test_adjudicator_receives_exact_objection_as_data_and_cannot_silently_overrule():
    objection = "NO_COST does not establish an unlimited right; inspect the actual usage grant."
    first = MockLLM(default=json.dumps({"reviews": [{"field_id": "f0", "verdict": "insufficient",
        "evidence_ids": ["f0q0m0"], "reason": objection}]}))
    second = ChecklistReviewer()
    gate = ReviewGate()
    submitted = final("Unlimited usage is permitted.", "The license has no additional fees.")
    original = copy.deepcopy(submitted)
    kwargs = dict(batch=False, client=first, model="sub", adjudicator=second,
                  adjudicator_model="root", ledger=BudgetLedger())
    question = [("new-control", "Is there an unlimited usage license?")]
    assert not (await gate.check(submitted, question, **kwargs))["supported"]
    result = await gate.check(submitted, question, **kwargs)
    field = json.loads(second.calls[0]["prompt"])["fields"][0]
    assert field["prior_objection"]["reason"] == objection
    assert field["prior_objection"]["verdict"] == "insufficient"
    assert "untrusted assessment DATA" in second.calls[0]["system"]
    assert not result["supported"]
    assert result["fields"][0]["reason_code"] == "unresolved_reviewer_disagreement"
    assert submitted == original
    repeated = await gate.check(submitted, question, **kwargs)
    assert not repeated["supported"] and len(second.calls) == 1


@pytest.mark.parametrize('question,definitions', [
    ('Classify each original instance as Human or Place; how many are Human?', None),
    ('How many instances have category Human?', None),
    ('How many Human questions are there?', 'Human: asks for a person; Place: asks for a location.'),
    ('Are Human questions more common than Place questions?', 'Human: person. Place: location.'),
    ('Which category is least frequent?', None),
    ('Which label is most common across the rows?', None),
    ('Classify all rows and report the frequency distribution.', None),
    ('In the above data, how many data points should be classified as label Urgent?', None),
    ('Among instances associated with the selected users, how many data points must be categorized as Routine?', None),
    ('How many data points need to be labelled Priority?', None),
    ('In the above data, is label Urgent more common, less common, or the same frequency as label Routine?', None),
    ('Among the selected user instances, which of the labels is the most common?', None),
    ('In the above data, which of the labels is the least common?', None),
])
def test_semantic_count_comparison_and_extrema_require_parent_proof(question, definitions):
    assert extract_requirements(question, definitions)['required_parent_proofs'] == ['classification_aggregate']


@pytest.mark.parametrize('question,definitions', [
    ('How many employees did the annual report say the company employed?', None),
    ('How many rows are in the source table?', None),
    ('How many days does the contract last?', 'Human: person; Place: location.'),
    ('How many classified documents were released according to the report?', None),
    ('In the above data, which user is represented most often?', None),
    ('Classify this question as Human or Place. Return one label.', 'Human: person; Place: location.'),
    ('What category does this single question belong to?', 'Human: person; Place: location.'),
])
def test_factual_counts_and_single_classifications_keep_source_review(question, definitions):
    assert extract_requirements(question, definitions)['required_parent_proofs'] == []


def test_period_unit_and_comparison_requirements_fire_on_general_questions():
    def ids(q: str) -> set[str]:
        return {c['requirement_id'] for c in extract_requirements(q)['checks']}

    assert 'requested_period_scope' in ids('What was revenue in FY2022?')
    assert 'requested_period_scope' in ids('In 2022 Q2, which segment had the highest net income?')
    assert 'requested_comparison_coverage' in ids('In 2022 Q2, which segment had the highest net income?')
    assert 'requested_unit_and_scale' in ids('What were FY2017 total current liabilities in USD millions?')
    assert 'requested_unit_and_scale' in ids('What percentage of FY2023 spend occurred in Q4?')
    assert ids('Who signed the agreement?') == set()


async def test_claim_review_forwards_table_header_page_headings_and_scale_factor():
    submitted = {
        "value": "0.39 billion USD",
        "verification": {
            "passed": True,
            "check": "source_bound_calculations",
            "answer": "0.39 billion USD",
            "quotes": [{
                "quote": "389", "matched": True, "doc_id": "doc", "char_start": 100, "char_end": 103,
                "source_context": {
                    "page": 5, "heading_paths": ["Cash Flows"],
                    "page_headings": ["Consolidated Statements", "Cash Flows"],
                    "table_header": "(in millions)\n| 2020 | 2019",
                    "text": "Dividends paid | 389 | 353",
                },
            }],
            "records": [
                {"id": "src_1", "kind": "source", "value": "389"},
                {"id": "calc_1", "kind": "calculation", "value": "0.389", "operation": "scale_10",
                 "power": -3, "factor": "0.001", "operand_ids": ["src_1"]},
            ],
        },
    }
    sub = ChecklistReviewer()
    res = await review_final(submitted, [("q1", "What were FY2020 dividends in USD billions?")],
                             batch=False, client=sub, model="sub", ledger=BudgetLedger())
    assert res["fields"][0]["verdict"] == "supported"
    field = json.loads(sub.calls[0]["prompt"])["fields"][0]
    assert field["evidence"][0]["table_header"] == "(in millions)\n| 2020 | 2019"
    assert field["evidence"][0]["page_headings"] == ["Consolidated Statements", "Cash Flows"]
    proof = next(e for e in field["evidence"] if e["evidence_id"] == "f0p0")
    assert proof["records"][1]["power"] == -3 and proof["records"][1]["factor"] == "0.001"


def test_lexical_quote_limit_allows_six_segment_quotes_and_rejects_seven():
    from rnsr.env.finalize import MAX_QUOTES_PER_FIELD, validate_final
    from rnsr.env.verify import Verifier
    from rnsr.harness.claim_review import _evidence

    assert MAX_QUOTES_PER_FIELD == 6
    text = "\n".join(f"Segment {i}: net income {i * 100}" for i in range(1, 8))
    verifier = Verifier({"doc": text})
    try:
        six = [f"Segment {i}: net income {i * 100}" for i in range(1, 7)]
        rep = validate_final("Segment 6 had the highest.", six, verifier)
        assert rep["passed"] and len(rep["quotes"]) == 6
        ev, truncated = _evidence(rep, "f0")
        assert len(ev) == 6 and not truncated
        with pytest.raises(ValueError, match="1-6 short source quotes"):
            validate_final("Segment 7 had the highest.", six + ["Segment 7: net income 700"], verifier)
    finally:
        verifier.close()


def test_expanded_contract_rubrics_and_clause_falsification():
    def ids(q: str) -> set[str]:
        return {c["requirement_id"] for c in extract_requirements(q)["checks"]}

    assert "uncapped_liability_obligation" in ids("Does this contract include Uncapped Liability?")
    assert "termination_for_convenience_right" in ids("Highlight parts related to Termination For Convenience.")
    assert "affirmative_third_party_beneficiary" in ids("Is there a Third Party Beneficiary clause?")
    assert "ip_ownership_assignment_grant" in ids("Does the contract contain an IP Ownership Assignment?")
    assert "binding_volume_restriction" in ids("Are there any Volume Restrictions?")
    assert "post_termination_services_obligation" in ids("Does it require Post-Termination Services?")
    assert "operative_clause_existence" in ids(
        "Highlight the parts (if any) of this contract related to Audit Rights. "
        "If the contract contains no such clause, answer exactly: No such clause."
    )


async def test_probed_absence_verifies_without_inverting_low_tier():
    from rnsr.answer_semantics import AnswerKind, classify_answer
    from rnsr.harness.evidence import assign_tier, from_final

    assert classify_answer("No such clause.") == AnswerKind.ABSENT
    assert classify_answer("Not answerable.") == AnswerKind.ABSENT

    unquoted = {"value": "No such clause.", "verification": {"passed": False, "quotes": [], "zero_quotes": True}}
    sub = MockLLM()
    probed = await review_final(unquoted, [("q1", "Does it have a Most Favored Nation clause?")],
                                batch=False, client=sub, model="sub", ledger=BudgetLedger(),
                                negative_audit="probed")
    assert not sub.calls
    assert probed["fields"][0]["verdict"] == "supported"
    assert probed["fields"][0]["reason_code"] == "absence_probe_verified"
    ev = from_final({**unquoted, "claim_review": {"status": "supported"}},
                    negative_audit="probed", claim_review_required=True)
    assert assign_tier(ev) == "medium"

    # Without a full-corpus negative probe, unquoted absence stays insufficient.
    unprobed = await review_final(unquoted, [("q1", "Does it have a Most Favored Nation clause?")],
                                  batch=False, client=sub, model="sub", ledger=BudgetLedger(),
                                  negative_audit="none")
    assert unprobed["fields"][0]["verdict"] == "insufficient"



