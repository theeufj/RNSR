"""Adaptive execution routing: spend DocDB's 2-3x overhead only where it buys value.

Five-arm evaluations established that within a context window on clean text,
plain REPL lookups match full DocDB on accuracy at 1/3 the cost and latency,
whereas DocDB's typed tables, certificates, and claim review pay off on:
  - corpora beyond ~100k tokens (~400k chars)
  - corpora with scanned/transcribed pages or untrusted tables / degraded health
  - computed numeric aggregations, financial ratios, or classification-count tasks
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from rnsr.config import Settings
from rnsr.harness.gates import derived_without_certificate

_LEAN_MAX_CHARS = 400_000   # ~100k tokens

_COMPLEX_CUES = re.compile(
    r"\b(?:sum|total|average|mean|median|aggregate|reconcile|how many|count|"
    r"percentage|percent|ratio|margin|turnover|working capital|effective tax|"
    r"classify|categoriz\w+|categoris\w+|most common|least common|more common|"
    r"less common|frequency|distribution|calculate|compute|net outstanding|"
    r"across all|per month|by project|breakdown)\b",
    re.IGNORECASE,
)

_VISUAL_CUES = re.compile(
    r"\b(?:chart|pie chart|bar chart|figure|figures|diagram|logo|image|images|"
    r"photo|photograph|cover (?:image|page|photo)|color|colour|colors|colours|"
    r"red words|rectangle|legend|visual|screenshot|graph|plot|map|slide \d+)\b",
    re.IGNORECASE,
)


def select_mode(
    questions: Sequence[str],
    manifest: dict | None,
    settings: Settings,
    *,
    metric_contract: dict | None = None,
    category_definitions: str | None = None,
) -> Literal["docdb", "lean"]:
    """Resolve ``auto`` routing into ``lean`` (REPL + quote verify) or ``docdb``."""
    mode = getattr(settings, "routing_mode", "docdb")
    if mode == "docdb":
        return "docdb"
    if mode == "lean" and metric_contract is None:
        return "lean"
    if metric_contract is not None or category_definitions:
        return "docdb"

    m = manifest or {}
    health = m.get("health") or {}
    if health.get("grade") in ("degraded", "blocked"):
        return "docdb"
    if int(health.get("scanned_pages_total") or 0) > 0:
        return "docdb"
    if int(health.get("tables_untrusted") or 0) > 0:
        return "docdb"

    chunk_stats = m.get("chunk_stats") or {}
    total_chars = int(chunk_stats.get("total_chars") or 0)
    if total_chars > _LEAN_MAX_CHARS:
        return "docdb"

    if any(_VISUAL_CUES.search(q or "") for q in questions):
        return "docdb"

    from rnsr.harness.claim_requirements import DOMAIN_RUBRICS, extract_requirements

    contract_req_ids = {spec["requirement_id"] for _, spec in DOMAIN_RUBRICS["contracts"]}
    if any(
        c["requirement_id"] in contract_req_ids
        for q in questions
        for c in extract_requirements(q or "")["checks"]
    ):
        return "docdb"

    n_tables = len(m.get("tables") or [])
    if any(_COMPLEX_CUES.search(q or "") for q in questions):
        if n_tables > 0 or total_chars > 50_000:
            return "docdb"
        # Classification-count cues even on flat text need DocDB's strict path.
        if any(re.search(r"\b(?:classify|categoriz|most common|least common|more common|frequency)\b",
                         q or "", re.IGNORECASE) for q in questions):
            return "docdb"

    return "lean"


def should_escalate_lean_review(
    final: dict,
    *,
    negative_audit: str,
    health_grade: str | None,
    batch_qids: list[str] | None,
) -> bool:
    """Escalate a lean-mode answer to semantic claim review on high-risk signals."""
    if health_grade in ("degraded", "blocked"):
        return True
    if negative_audit == "flagged":
        return True
    return bool(derived_without_certificate(final, batch_qids))
