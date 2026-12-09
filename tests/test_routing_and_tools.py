"""Adaptive routing, DocDB shell ergonomics, unified FINAL, and playbook rubrics."""

from __future__ import annotations

import json
import re

import pytest

from rnsr.config import Settings
from rnsr.env.sandbox import SandboxedRepl
from rnsr.harness.claim_requirements import extract_requirements
from rnsr.harness.loop import EnvSpec, RootRunner
from rnsr.harness.routing import select_mode, should_escalate_lean_review
from rnsr.ingest.model import Element, ParsedDocument, RawTable
from rnsr.ingest.pipeline import ingest
from rnsr.llm.mock import MockLLM


@pytest.fixture
def sample_corpus(tmp_path):
    def parse(path):
        return ParsedDocument(
            doc_id="acme", source_path=str(path), sha256="a" * 64, n_pages=1,
            parser="fake",
            elements=[
                Element("text", "Signed by Ada Lovelace on 12 May 2026.\nRevenue total: $350.", 1),
                Element("table", "Item | Amount\nAlpha | 100\nBeta | 250", 1),
            ],
            tables=[RawTable(
                page=1,
                header=["Item", "Amount"],
                rows=[["Alpha", "100"], ["Beta", "250"]],
                extractor="docling",
            )],
        )

    out = tmp_path / "corpus.db"
    ingest([tmp_path / "acme.pdf"], out, parse=parse)
    return out


def test_select_mode_routes_clean_small_lookups_to_lean_and_complex_to_docdb():
    s = Settings(routing_mode="auto")
    clean_small = {
        "chunk_stats": {"total_chars": 25_000},
        "health": {"grade": "ok", "scanned_pages_total": 0, "tables_untrusted": 0},
        "tables": [],
    }
    assert select_mode(["Who signed the agreement?"], clean_small, s) == "lean"
    # Large corpus beyond ~100k tokens routes to docdb
    large = {**clean_small, "chunk_stats": {"total_chars": 500_000}}
    assert select_mode(["Who signed?"], large, s) == "docdb"
    # Scanned corpus routes to docdb
    scanned = {**clean_small, "health": {"grade": "ok", "scanned_pages_total": 3, "tables_untrusted": 0}}
    assert select_mode(["Who signed?"], scanned, s) == "docdb"
    # Tabular aggregation cue routes to docdb
    tabular = {**clean_small, "tables": [{"table_name": "t_1"}]}
    assert select_mode(["What is the total outstanding balance?"], tabular, s) == "docdb"
    # Explicit pin overrides auto
    assert select_mode(["Who signed?"], clean_small, Settings(routing_mode="docdb")) == "docdb"
    assert select_mode(["What is the total?"], large, Settings(routing_mode="lean")) == "lean"


def test_lean_review_escalation_rules():
    clean_final = {
        "value": "Ada Lovelace",
        "verification": {"passed": True, "quotes": [{"quote": "Signed by Ada Lovelace", "matched": True}]},
    }
    assert not should_escalate_lean_review(
        clean_final, negative_audit="probed", health_grade="ok", batch_qids=None
    )
    assert should_escalate_lean_review(
        clean_final, negative_audit="flagged", health_grade="ok", batch_qids=None
    )
    assert should_escalate_lean_review(
        clean_final, negative_audit="probed", health_grade="degraded", batch_qids=None
    )
    derived_final = {
        "value": "$350.00",
        "verification": {"passed": True, "quotes": [{"quote": "Alpha | 100", "matched": True}]},
    }
    assert should_escalate_lean_review(
        derived_final, negative_audit="probed", health_grade="ok", batch_qids=None
    )


async def test_docdb_exposes_shell_helpers_and_unified_final(sample_corpus):
    async with SandboxedRepl() as repl:
        await repl.start(mode="docdb", corpus_db=str(sample_corpus))
        shell = await repl.exec_cell(
            "print(ls())\nprint(grep('Ada'))\nprint(read('acme', 1, 1))"
        )
        assert shell.ok, shell.error
        assert "acme" in shell.stdout and "Ada Lovelace" in shell.stdout

        calc = await repl.exec_cell(
            "a = source_number('t_acme_001', 1, 'amount')\n"
            "b = source_number('t_acme_001', 2, 'amount')\n"
            "r = calculate('sum', [a['id'], b['id']])\n"
            "FINAL(calc=r['id'])"
        )
        assert calc.ok, calc.error
        assert calc.final["value"] == "350"
        assert calc.final["verification"]["check"] == "source_bound_calculation"


_CALC_SETUP = (
    "a = source_number('t_acme_001', 1, 'amount')\n"
    "b = source_number('t_acme_001', 2, 'amount')\n"
    "s = calculate('sum', [a['id'], b['id']])\n"
    "r = calculate('divide', [a['id'], s['id']])\n"      # 100 / 350 = 0.2857...
)


async def test_unified_final_renders_the_sentence_given_with_a_calculation(sample_corpus):
    """Seen live: FINAL(calc=..., template=...) returned the bare number, so a
    yes/no question was answered "1.5671" and marked wrong."""
    async with SandboxedRepl() as repl:
        await repl.start(mode="docdb", corpus_db=str(sample_corpus))
        setup = await repl.exec_cell(_CALC_SETUP + "print(r['value'])")
        assert setup.ok, setup.error
        raw = setup.stdout.strip()
        assert raw.startswith("0.2857")             # so rounding below has work to do

        res = await repl.exec_cell(
            "FINAL(calc=r['id'], template='No. The ratio is {value}, below one.', decimals=2)")
        assert res.ok, res.error
        assert res.final["value"] == "No. The ratio is 0.29, below one."
        report = res.final["verification"]
        assert report["check"] == "source_bound_calculations" and report["passed"] is True
        assert report["calculation_answers"]["value"]["value"] == raw

        # An answer and quotes passed alongside the template are redundant, not an error.
        both = await repl.exec_cell(
            "FINAL(answer='No. The ratio is 0.29.', quotes=['Alpha'], calc=r['id'], "
            "template='No. The ratio is {value}.', decimals=2)")
        assert both.ok, both.error
        assert both.final["value"] == "No. The ratio is 0.29."

        rounded = await repl.exec_cell("FINAL(calc=r['id'], decimals=1)")
        assert rounded.ok, rounded.error
        assert rounded.final["value"] == "0.3"


@pytest.mark.parametrize("call,message", [
    ("FINAL('No. The ratio is below one.', calc=r['id'])", "does not accept answer text"),
    ("FINAL(answer='No.', quotes=['Alpha'], calc=r['id'])", "does not accept answer text"),
    ("FINAL(calc=r['id'], calcs={'value': r['id']}, template='{value}')", "not both"),
    ("FINAL(calc=r['id'], template='Ratio for FY2022 is {value}.')", "numeric answer literals"),
    ("FINAL('Ada Lovelace', quotes=['Signed by Ada Lovelace'], decimals=2)", "require calc="),
])
async def test_unified_final_refuses_wording_it_would_otherwise_discard(sample_corpus, call, message):
    async with SandboxedRepl() as repl:
        await repl.start(mode="docdb", corpus_db=str(sample_corpus))
        res = await repl.exec_cell(_CALC_SETUP + call)
        assert not res.ok and res.final is None
        assert message in res.error


async def test_unified_final_classification_and_batch_classifications(sample_corpus):
    async def mock_batch(req):
        replies = []
        for prompt in req["prompts"]:
            items = []
            for rowid, raw in re.findall(r"^(\d+)\. (\{.*\})$", prompt, re.MULTILINE):
                label = "high" if json.loads(raw)["item"] == "Beta" else "low"
                items.append(f"{rowid}. {label}")
            replies.append("\n".join(items))
        return {"results": replies}

    async with SandboxedRepl(rpc_handlers={"llm_batch": mock_batch}) as repl:
        await repl.start(mode="docdb", corpus_db=str(sample_corpus))
        res = await repl.exec_cell(
            "res = semantic_classify('t_acme_001', 'tier', 'classify', "
            "allowed_labels=['low', 'high'], where='rowid <= 2', expected_count=2)\n"
            "FINAL_BATCH({'q1': 'Ada Lovelace', 'q2': 'x'}, "
            "quotes={'q1': ['Signed by Ada Lovelace']}, "
            "classifications={'q2': {'table': 't_acme_001', 'column': 'tier', "
            "'operation': 'count', 'labels': ['high'], "
            "'annotation_version': res['annotation_version']}})"
        )
        assert res.ok, res.error
        assert res.final["value"] == {"q1": "Ada Lovelace", "q2": "Answer: 1"}
        assert res.final["verification"]["q2"]["check"] == "classification_aggregate"


async def test_lean_mode_skips_claim_review_for_clean_quoted_lookup(sample_corpus, tmp_path):
    from rnsr.db.artifact import CorpusDB

    with CorpusDB(sample_corpus) as db:
        manifest = db.manifest_dict()
        manifest["health"] = {"grade": "ok", "scanned_pages_total": 0, "tables_untrusted": 0}
        manifest["tables"] = []

    root = MockLLM().script("```python\nFINAL('Ada Lovelace', quotes=['Signed by Ada Lovelace'])\n```")
    sub = MockLLM(default="COMPLETE")
    runner = RootRunner(root_client=root, root_model="root", sub_client=sub, sub_model="sub",
                        settings=Settings(routing_mode="auto", claim_review_enabled=True))
    env = EnvSpec(mode="auto", corpus_db=str(sample_corpus), manifest=manifest)
    res = await runner.run("Who signed the agreement?", env, run_dir=tmp_path)
    assert res.status == "final" and res.answer == "Ada Lovelace"
    # Clean lean lookup ran completeness check only, skipping claim review entirely.
    assert len(sub.calls) == 1
    assert res.evidence.tier == "high"


def test_domain_rubrics_filter_benchmark_clause_checks():
    generic = extract_requirements("Does this contract impose price restrictions?", domain_rubrics=[])
    assert generic["checks"] == []
    contracts = extract_requirements("Does this contract impose price restrictions?", domain_rubrics=["contracts"])
    assert any(c["requirement_id"] == "actual_price_constraint" for c in contracts["checks"])
