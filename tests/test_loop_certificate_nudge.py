"""The certificate nudge: a numeric final that is neither quoted nor certified goes back once."""
from rnsr.harness.loop import derived_without_certificate


def _lex(quote):
    return {"check": "lexical_source_match", "passed": True, "quotes": [{"quote": quote, "matched": True}]}


def test_derived_without_certificate_flags_only_unquoted_uncertified_numbers():
    final = {"value": {"a": "7.9%, the mean of the two rates", "b": "$1,615.9 million (balance sheet)",
                       "c": "Yes, three segments", "d": "42", "e": "NOT_FOUND"},
             "verification": {"a": _lex("rates were 12.6 and 5.7"),
                              "b": _lex("Trade receivables, net | 1,615.9"),
                              "c": _lex("three segments"),
                              "d": {"check": "source_bound_calculation", "passed": True, "quotes": []},
                              "e": _lex("")}}
    assert derived_without_certificate(final, ["a", "b", "c", "d", "e"]) == ["a"]
    assert derived_without_certificate({"value": "101.5%", "verification": _lex("4,713,500")}, None) == ["answer"]
    assert derived_without_certificate({"value": "101.5%", "verification": _lex("101.5")}, None) == []
    assert derived_without_certificate({"value": {"a": "12"}, "verification": {}}, ["a"]) == []   # no report: not ours to judge


def test_zero_is_an_absence_claim_not_a_derivation():
    assert derived_without_certificate({"value": "0 — no restructuring line item", "verification": _lex("Goodwill")}, None) == []
    assert derived_without_certificate({"value": "0.0%", "verification": _lex("x")}, None) == []


def test_headline_number_prefers_quantities_over_dates_and_years():
    from rnsr.harness.loop import _headline_number

    assert _headline_number("Amcor's FY2020 year-end (June 30, 2020) receivables were $1,615.9 million") == "1615.9"
    assert _headline_number("Block FY2016 working capital ratio = 1.73 (current assets / liabilities)") == "1.73"
    assert _headline_number("Amazon's FY2017 DPO is 93.86 days. Formula: 365 x AP") == "93.86"
    assert _headline_number("In 2022 the company reported 3 segments.") == "3"
    assert _headline_number("Gross margin is not a useful metric. It had 2 lines.") is None   # second sentence
    assert _headline_number("No acquisitions in fiscal 2022 (ended Jan 28, 2023) or 2021 (ended Jan 29, 2022).") is None
    assert _headline_number("Per Note 2 of the Q2 2023 10-Q, no spin-off is planned.") is None


def test_answer_form_gap_catches_raw_table_rows_and_double_negatives():
    from rnsr.harness.gates import answer_form_gap

    assert answer_form_gap({"value": "Total current liabilities | 5,466,312 | 4,586,657"}, None) is not None
    assert answer_form_gap({"value": "The effective tax rate decreased by -3.0 percentage points."}, None) is not None
    assert answer_form_gap({"value": "The effective tax rate changed by -3.0 percentage points."}, None) is None
    assert answer_form_gap({"value": "$5,466.3 million in FY2017."}, None) is None
    cuad_q = [("q1", "Highlight the parts (if any) related to Non-Disparagement. If the contract contains no such clause, answer exactly: No such clause.")]
    hedged = "No express non-disparagement clause (no mention of disparagement). Closest language to be reviewed by a lawyer: Section 8.4."
    assert answer_form_gap({"value": hedged}, None, questions=cuad_q) is not None
    assert answer_form_gap({"value": "No such clause."}, None, questions=cuad_q) is None

