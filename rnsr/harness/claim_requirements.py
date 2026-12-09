"""Question-derived evidence requirements, never inferred from reference answers.

These distinctions constrain what a reviewer must establish. They do not decide
whether a particular source satisfies a category or manufacture a replacement
answer. Caller definitions and the exact question remain the task authority.
"""
from __future__ import annotations

import re

VERSION = "task-requirements-v4"

_PRICE = {
    "requirement_id": "actual_price_constraint",
    "requirement": (
        "For a claimed price restriction, identify a binding constraint on the actual price a party may "
        "charge, raise or reduce (such as a floor, ceiling, price approval or mandated pricing rule). "
        "A royalty/fee valuation basis for an already-permitted discounted sale is not by itself a "
        "restriction on the sale price. Distinguish the price charged to the buyer from the amount "
        "used to calculate payments to another party. Financial consequences alone do not establish "
        "a prohibition on raising or lowering prices."
    ),
    "support_example": "The retailer shall not sell the product below the agreed minimum resale price.",
    "insufficient_example": "If a product is sold below list price, royalties are still calculated using list price.",
}
_EXCLUSIVE = {
    "requirement_id": "exclusive_counterparty_commitment",
    "requirement": (
        "For a claimed exclusive dealing commitment, identify the exclusive counterparty/relationship "
        "and the actual duty to obtain requirements from that party or refrain from dealing with "
        "third parties in the requested scope. Approval of a pool of suppliers (including a "
        "franchisor's approved-supplier list) is a qualification rule, NOT sole-source procurement "
        "or exclusive dealing with the counterparty. A non-compete or non-solicitation "
        "restriction limited to competitors/customer diversion does not alone establish exclusivity "
        "with the counterparty. Do not expand a competitor restriction to all other parties; inspect "
        "the operative obligation, covered transactions and beneficiaries against the question."
    ),
    "support_example": "Buyer shall purchase all of its requirements for these components exclusively from Seller.",
    "insufficient_example": "Buyer may use any approved supplier and must not divert customers to competitors.",
}
_UNLIMITED = {
    "requirement_id": "affirmative_unlimited_usage_grant",
    "requirement": (
        "For a claimed enterprise/all-you-can-eat/unlimited usage licence, identify affirmative "
        "language granting the relevant unlimited or enterprise-wide usage scope. No additional "
        "cost, royalty-free status, or the absence of an express cap in a short excerpt does not "
        "establish unlimited usage. Do not infer an affirmative unlimited right from silence. "
        "A genuine unlimited grant may still have a fixed term, territory or permitted purpose."
    ),
    "support_example": "Licensee may deploy unlimited copies to any number of users throughout its enterprise during the term.",
    "insufficient_example": "Licensee may use the data at no additional cost solely to operate the licensed business.",
}
_DIRECTION = {
    "requirement_id": "requested_direction",
    "requirement": (
        "The requested result is direction (increase/decrease or higher/lower), not a precise amount "
        "or reconstruction of a separate financial line item. Relevant narrative evidence can "
        "establish direction without exact amounts. For an expense as a share of sales, expense "
        "deleverage means its share increased and expense leverage means its share decreased, "
        "when that is the stated source context. Do not substitute the direction of a combined "
        "expense total for the requested component. An answer claiming NOT_FOUND solely because "
        "exact amounts are absent does not answer a directional question when the relevant "
        "direction is stated. A missing period/scope still requires retrieval rather than guessing."
    ),
    "support_example": "Payroll deleverage increased the payroll share of sales; no separate payroll dollar amount is needed to state that direction.",
    "insufficient_example": "The direction cannot be answered because exact payroll dollars are not separately reported.",
}


def requires_classification_proof(question: str, category_definitions: str | None = None) -> bool:
    """Identify semantic classification aggregates, not ordinary factual counts.

    Caller labels are task vocabulary, never expected counts. Requiring the
    parent proof prevents a reviewer from replacing strict recorded row labels
    with an informal recount from quoted examples.
    """
    text = " ".join(question.casefold().split())
    aggregate = bool(re.search(
        r"\b(?:how many|count(?:s|ed|ing)?|number of|frequency|frequencies|distribution|"
        r"breakdown|aggregate|aggregating|aggregation|most common|least common|"
        r"more common|less common|most frequent|least frequent|more frequent|less frequent|"
        r"highest frequency|lowest frequency)\b", text))
    if not aggregate:
        return False
    explicit = bool(re.search(
        r"\b(?:classify|classifying|categorize|categorizing|categorise|categorising|"
        r"labeling|labelling)\b", text))
    # Requested passive classification is an action too. A factual phrase
    # such as "classified documents were released" does not request one.
    requested_passive = bool(re.search(
        r"\b(?:should|must|need to) be (?:classified|categorized|categorised|labeled|labelled)\b", text))
    population = bool(re.search(r"\b(?:instances?|rows?|records?|examples?|items?|entries|questions?|comments?|utterances?|data points?)\b", text))
    categories = bool(re.search(r"\b(?:categor(?:y|ies)|labels?|classes|classification)\b", text))
    category_comparison = categories and bool(re.search(
        r"\b(?:frequency|frequencies|(?:most|least|more|less) (?:common|frequent))\b", text))
    if explicit or requested_passive or (population and categories) or category_comparison:
        return True
    definitions = category_definitions or ""
    if not definitions.strip():
        return False
    # Common caller rubric formats: "Positive: ...; Negative: ..." or one
    # definition per line/sentence. A category word in a count question signals
    # label aggregation; unrelated definitions must not turn a factual employee
    # count or contract duration into a semantic classification task.
    labels = re.findall(r"(?:^|[.;\n])\s*([^:;.\n]{1,80}):", definitions)
    return bool(categories or any(re.search(r"(?<!\w)" + re.escape(label.strip().casefold()) +
                                           r"(?!\w)", text) for label in labels if label.strip()))


_UNCAPPED_LIABILITY = {
    "requirement_id": "uncapped_liability_obligation",
    "requirement": (
        "For a claimed uncapped-liability clause, require explicit language removing or carving "
        "out a liability cap for breach or indemnification (e.g. 'unlimited liability' or 'not "
        "subject to the limitation of liability'). Routine mutual indemnification or the mere "
        "absence of a dollar cap clause in the contract does NOT constitute an uncapped-liability "
        "clause; reject answers that flag standard indemnity or missing caps."
    ),
    "support_example": "Liability for breach of confidentiality or IP infringement shall be uncapped and excluded from Section 12's cap.",
    "insufficient_example": "Party A shall indemnify Party B against third-party claims (with no mention of removing a cap).",
}
_TERM_CONVENIENCE = {
    "requirement_id": "termination_for_convenience_right",
    "requirement": (
        "For a claimed termination-for-convenience right, require an affirmative right to "
        "terminate without cause, at will, or for any reason upon notice. Termination triggered "
        "by default, material breach, insolvency, failure to meet targets, or expiration/non-renewal "
        "is NOT termination for convenience."
    ),
    "support_example": "Either party may terminate this Agreement at any time without cause upon 30 days' written notice.",
    "insufficient_example": "We may terminate this Agreement upon written notice if you commit a material breach.",
}
_THIRD_PARTY_BEN = {
    "requirement_id": "affirmative_third_party_beneficiary",
    "requirement": (
        "For a claimed third-party beneficiary clause, require affirmative language granting "
        "enforceable contract rights to a non-party third party. Standard boilerplate stating the "
        "agreement is 'for the sole benefit of the parties and creates no third-party beneficiaries' "
        "explicitly DENIES third-party beneficiary rights; routine indemnification of officers or "
        "affiliates alone is not a general third-party beneficiary grant."
    ),
    "support_example": "Affiliates of Licensee are expressly designated third-party beneficiaries entitled to enforce Section 4.",
    "insufficient_example": "This Agreement is for the sole benefit of the parties hereto and confers no rights on any third party.",
}
_IP_ASSIGNMENT = {
    "requirement_id": "ip_ownership_assignment_grant",
    "requirement": (
        "For a claimed IP ownership assignment, require affirmative language transferring/assigning "
        "ownership of newly created or developed intellectual property to the counterparty. "
        "A representation about pre-existing IP ownership, retention of background IP, or a license "
        "grant is NOT an IP ownership assignment."
    ),
    "support_example": "Contractor hereby assigns to Client all right, title, and interest in Deliverables created hereunder.",
    "insufficient_example": "Licensor represents that it owns the Licensed IP and grants Licensee a non-exclusive license.",
}
_VOLUME_RESTRICTION = {
    "requirement_id": "binding_volume_restriction",
    "requirement": (
        "For a claimed volume restriction, require a binding quantitative quota, floor, or cap on "
        "units purchased, produced, or sold (e.g., minimum units per quarter or maximum order volume). "
        "A minimum dollar royalty fee, minimum revenue spend, or threshold that merely changes pricing "
        "tiers is NOT a volume restriction."
    ),
    "support_example": "Distributor shall purchase at least 10,000 units per calendar year.",
    "insufficient_example": "Franchisee shall pay a minimum monthly royalty fee of $1,500.",
}
_POST_TERM_SERVICES = {
    "requirement_id": "post_termination_services_obligation",
    "requirement": (
        "For a claimed post-termination services clause, require an affirmative duty to provide "
        "ongoing transition, migration, or support services after termination. Standard survival "
        "of confidentiality, accrued payment duties, return of materials, or post-termination "
        "non-competes are NOT post-termination services."
    ),
    "support_example": "Upon termination, Vendor shall provide transition assistance for up to 90 days at standard rates.",
    "insufficient_example": "Termination shall not release either party from accrued payment or confidentiality obligations.",
}
_CLAUSE_EXISTENCE = {
    "requirement_id": "operative_clause_existence",
    "requirement": (
        "Falsify over-claiming: verify the cited excerpt actually creates the operative legal "
        "obligation asked for in the question — not tangential boilerplate, a disclaimer denying "
        "that right, or an adjacent clause. If the contract contains no such operative clause, "
        "an affirmative answer quoting unrelated language is contradicted/insufficient."
    ),
}

# Domain-specific review rubrics, selectable via Playbook.review_rubrics.
# Kept out of core generic policy so non-contract/non-financial workloads do
# not inherit benchmark-specific clause definitions unless opted in.
DOMAIN_RUBRICS: dict[str, tuple[tuple[str, dict], ...]] = {
    "contracts": (
        ("price", _PRICE),
        ("exclusive", _EXCLUSIVE),
        ("unlimited", _UNLIMITED),
        ("uncapped_liability", _UNCAPPED_LIABILITY),
        ("termination_for_convenience", _TERM_CONVENIENCE),
        ("third_party_beneficiary", _THIRD_PARTY_BEN),
        ("ip_ownership_assignment", _IP_ASSIGNMENT),
        ("volume_restriction", _VOLUME_RESTRICTION),
        ("post_termination_services", _POST_TERM_SERVICES),
        ("clause_existence", _CLAUSE_EXISTENCE),
    ),
    "financial": (
        ("direction", _DIRECTION),
    ),
}


def extract_requirements(
    question: str,
    category_definitions: str | None = None,
    *,
    domain_rubrics: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Produce bounded review criteria solely from the caller's task wording.

    ``domain_rubrics`` selects which domain rule packs apply (e.g.
    ``['contracts']``, ``['financial']``, or ``[]`` for strictly generic review).
    ``None`` retains all registered rubrics for direct backward compatibility.
    """
    active = set(DOMAIN_RUBRICS if domain_rubrics is None else domain_rubrics)
    text = " ".join(question.casefold().split())
    amount = bool(re.search(r"\b(?:by how much|how much|what (?:was|is|were|are) the (?:amount|percentage|ratio)|calculate|compute|quantify)\b", text))
    direction = bool(re.search(
        r"\b(?:increas(?:e|ed|ing) or decreas(?:e|ed|ing)|decreas(?:e|ed) or increas(?:e|ed)|"
        r"higher or lower|rose or fell|risen or fallen|increase versus decrease|direction)\b", text))
    checks = []
    if "contracts" in active:
        if re.search(r"\bprice restrictions?\b|\brestriction\w* on\b.{0,90}\b(?:raise|reduce|change)\b.{0,35}\bprices?\b", text):
            checks.append(dict(_PRICE))
        if re.search(r"\bexclusivity\b|\bexclusive dealing\b|\bexclusive counterparty\b|\bsole[- ]source\b", text):
            checks.append(dict(_EXCLUSIVE))
        if (re.search(r"\bunlimited\b|\ball[- /]you[- ]can[- ]eat\b|\benterprise\b", text)
                and re.search(r"\bli[cs]en[cs]e\b|\blicen[cs]ing\b", text)):
            checks.append(dict(_UNLIMITED))
        if re.search(r"\buncapped liability\b|\bunlimited liability\b", text):
            checks.append(dict(_UNCAPPED_LIABILITY))
        if re.search(r"\btermination for convenience\b|\bterminate without cause\b|\bterminate at will\b", text):
            checks.append(dict(_TERM_CONVENIENCE))
        if re.search(r"\bthird[- ]party beneficiar(?:y|ies)\b", text):
            checks.append(dict(_THIRD_PARTY_BEN))
        if re.search(r"\bip ownership assignment\b|\bassign(?:s|ment)? of (?:intellectual property|ip)\b", text):
            checks.append(dict(_IP_ASSIGNMENT))
        if re.search(r"\bvolume restrictions?\b|\bminimum (?:volume|quantity)\b", text):
            checks.append(dict(_VOLUME_RESTRICTION))
        if re.search(r"\bpost[- ]termination services?\b|\btransition assistance\b", text):
            checks.append(dict(_POST_TERM_SERVICES))
        if re.search(r"highlight the parts \(if any\) of this contract|if the contract contains no such clause", text):
            checks.append(dict(_CLAUSE_EXISTENCE))
    if "financial" in active and direction and not amount:
        checks.append(dict(_DIRECTION))
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b|(?<=fy)(?:19|20)\d{2}\b", text)))
    quarter = bool(re.search(r"\bquarter\b|\bq[1-4]\b", text))
    fiscal = bool(re.search(r"\bfy\s*\d|\bfiscal\b", text))
    if years or quarter:
        checks.append({
            "requirement_id": "requested_period_scope",
            "requirement": (
                "Establish the requested period from the evidence's actual table_header, column labels, "
                "or headings. A publication date is not automatically the fiscal period. A quarter "
                "cannot stand in for a full fiscal year, and a prior-year column or a heading for one "
                "period cannot be attached to a value or narrative from another. When a filing covers a "
                "12-month fiscal period ending in or adjacent to (±1 year) the requested calendar year "
                "under a shifted fiscal label (e.g., year ended Jan 2023 labeled 'fiscal 2022', or "
                "'FY 2001-02' ended Mar 2002), accept an answer that reports that period's value AND "
                "explicitly discloses the filing's exact period label and end date. NEVER allow a "
                "multi-year substitution (>1 year apart, e.g. a 2013 survey for a 2022 question): "
                "those must be rejected as Not answerable / NOT_FOUND."
            ),
        })
    if re.search(
        r"\bin\s+(?:usd\s+|us\s+)?(?:thousands|millions|billions|dollars|rupees|lacs|lakhs|crores)\b|"
        r"\b(?:per share|basis points|bps|percentage|percent)\b|%",
        text,
    ):
        checks.append({
            "requirement_id": "requested_unit_and_scale",
            "requirement": (
                "Verify the answer states its quantity in the unit and scale requested by the question "
                "(not raw unscaled table units or a raw pipe-delimited table row). If a source table is "
                "in thousands or millions, verify any scaling (such as scale_10) matches the table_header "
                "unit banner and the requested unit."
            ),
        })
    if (
        re.search(r"\b(?:highest|lowest|largest|smallest|most|least|best|worst|top|bottom)\b", text)
        and re.search(
            r"\b(?:which|who|what|segment|region|category|product|division|company|perform|had the|was the|is the)\b",
            text,
        )
    ):
        checks.append({
            "requirement_id": "requested_comparison_coverage",
            "requirement": (
                "For a comparative or superlative claim, verify that cited evidence covers the compared "
                "alternatives in the requested scope, not only the single winning item."
            ),
        })
    return {
        "version": VERSION,
        "answer_form": "direction" if direction and not amount else "quantity_or_calculation" if amount else "as_asked",
        "requested_years": years,
        "requested_period_scope": "quarter" if quarter else "fiscal_year" if fiscal else "as_asked",
        "required_parent_proofs": (["classification_aggregate"]
                                   if requires_classification_proof(question, category_definitions) else []),
        "checks": checks,
        "definition_policy": (
            "Apply the exact caller question and supplied category definitions. These generic "
            "distinctions do not broaden a category. For negative/absence answers, establish "
            "coverage of the requested source scope; a missing qualifying excerpt alone is insufficient."
        ),
    }
