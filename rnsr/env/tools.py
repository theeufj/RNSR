"""Builds the preloaded docdb namespace inside the sandbox child (spec §4).

    db                 sqlite3 connection (read-only source artifact)
    doc                dict: doc_id -> full raw text
    manifest           dict form of the manifest
    semantic_annotate  batched sub-LM pass writing a real column (§4.1)
    search             the tiered ladder (§5)
    verify             exact quote matching (§6)
    source_context     retained section/page context for a span or table row
    schema_map         cross-table column-correspondence proposals (§9)

llm_query/llm_map/FINAL/FINAL_VAR are installed by the child itself.
"""

from __future__ import annotations

import json
import sqlite3
from numbers import Integral


def build_namespace(corpus_db: str, child, init_msg: dict) -> dict:
    from rnsr.db.artifact import CorpusDB
    from rnsr.env.search import Ladder
    from rnsr.env.verify import Verifier

    with CorpusDB(corpus_db, mode="ro") as ro:
        manifest = ro.manifest_dict()

    from pathlib import Path

    conn = sqlite3.connect(Path(corpus_db).resolve().as_uri() + "?mode=ro", uri=True)
    from rnsr.db.schema import apply_read_pragmas, quote_ident, validate_frozen

    apply_read_pragmas(conn)  # mmap-backed reads via the shared OS page cache
    validate_frozen(conn)

    def _authorizer(action, _arg1, _arg2, _dbname, _source):
        if action == sqlite3.SQLITE_ATTACH:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_authorizer)
    from rnsr.env.lazydoc import LazyDoc

    doc = LazyDoc(conn)  # bounded memory at any corpus size
    initial_generation = tuple(conn.execute(
        "SELECT doc_id,sha256,content_sha256,ingested_at FROM documents ORDER BY doc_id"
    ).fetchall())

    def _check_generation() -> None:
        current = tuple(conn.execute(
            "SELECT doc_id,sha256,content_sha256,ingested_at FROM documents ORDER BY doc_id"
        ).fetchall())
        if current != initial_generation:
            raise ValueError("source changed; restart the sandbox session")

    verifier = Verifier(doc)
    ladder = Ladder(
        conn=conn, doc=doc, manifest=manifest, rpc=child.rpc,
        expansion_max_rounds=init_msg.get("expansion_max_rounds", 3),
        enable_embeddings=init_msg.get("enable_embeddings", True),
        embed_auto_max_chunks=init_msg.get("embed_auto_max_chunks", 1000),
    )
    def semantic_annotate(table, new_col, prompt, *, where=None, batch_size=None,
                          model="sub", force=False, votes=1, allowed_labels=None):
        result = child.rpc({"op": "annotate", "table": table, "new_col": new_col,
                            "prompt": prompt, "where": where,
                            "batch_size": batch_size, "model": model,
                            "force": force, "votes": votes, "allowed_labels": allowed_labels})
        # The parent owns all writes; refresh metadata after a successful write.
        with CorpusDB(corpus_db, mode="ro") as refreshed:
            manifest.update(refreshed.manifest_dict())
        return result["result"]

    def semantic_classify(table, new_col, prompt, *, allowed_labels, where, expected_count,
                          model="sub", votes=1, batch_size=None, force=False):
        # DataFrame counts are commonly NumPy integers. Normalize before the
        # JSON RPC transport; accepting strings or floats would weaken scope checks.
        if (not isinstance(expected_count, Integral) or isinstance(expected_count, bool)
                or expected_count < 0):
            raise ValueError("expected_count must be a nonnegative integer")
        expected_count = int(expected_count)
        result = child.rpc({'op': 'classify', 'table': table, 'new_col': new_col,
                            'prompt': prompt, 'allowed_labels': allowed_labels, 'where': where,
                            'expected_count': expected_count, 'model': model, 'votes': votes,
                            'batch_size': batch_size, 'force': force})
        with CorpusDB(corpus_db, mode='ro') as refreshed:
            manifest.update(refreshed.manifest_dict())
        return result['result']

    def classification_counts(table, column, *, annotation_version=None):
        payload = {'op': 'classification_counts', 'table': table, 'column': column}
        if annotation_version is not None:
            payload['annotation_version'] = annotation_version
        return child.rpc(payload)['result']

    def FINAL_CLASSIFICATION(table, column, operation, labels=None, *, annotation_version=None):  # noqa: N802
        from rnsr.env.final_answer import FinalAnswer

        arguments = {'table': table, 'column': column, 'operation': operation, 'labels': labels}
        if annotation_version is not None:
            arguments['annotation_version'] = annotation_version
        result = child.rpc({'op': 'classification_final', **arguments})['result']
        raise FinalAnswer(result['answer'], is_var=True,
                          verification={'check': 'classification_aggregate', **arguments,
                                        'annotation_version': result['verification']['classification']['annotation_version']})

    def schema_map(table_a: str, table_b: str) -> list[dict]:
        """Sub-LM *proposals* for column correspondences — never auto-applied."""
        def describe(name: str) -> str:
            t = next((t for t in manifest.get("tables", [])
                      if t["table_name"] == name), None)
            cols = [c["name"] for c in (t or {}).get("schema", [])]
            rows = conn.execute(
                f"SELECT * FROM {quote_ident(name)} LIMIT 3"
            ).fetchall()
            return f"{name}: columns={cols} sample_rows={rows[:3]}"

        prompt = (
            "Two tables extracted from different documents may describe the "
            "same kind of data with drifted headers.\n"
            f"A) {describe(table_a)}\nB) {describe(table_b)}\n\n"
            'Propose column correspondences as JSON: [{"a": "<colA>", '
            '"b": "<colB>", "confidence": 0-1, "reason": "..."}]. '
            "Only include pairs you believe correspond. Return only JSON."
        )
        reply = child.rpc({"op": "llm_batch", "prompts": [prompt],
                           "model": "sub"})["results"][0]
        try:
            proposals = json.loads(reply[reply.find("["): reply.rfind("]") + 1])
            return proposals if isinstance(proposals, list) else []
        except (json.JSONDecodeError, ValueError):
            return []

    def ls(pattern: str | None = None) -> list[str]:
        """Sorted document IDs in the corpus (optionally regex-filtered)."""
        import re as _re

        ids = sorted(doc.keys())
        if pattern is None:
            return ids
        rx = _re.compile(pattern, _re.IGNORECASE)
        return [d for d in ids if rx.search(d)]

    def read(doc_id: str, start: int = 1, end: int | None = None) -> str:
        """Numbered line range (1-based, inclusive) of one document."""
        lines = doc[doc_id].splitlines()
        stop = len(lines) if end is None else min(end, len(lines))
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(max(1, start), stop + 1))

    def grep(pattern: str, doc_id: str | None = None, *, max_hits: int = 50,
             context: int = 0, ignore_case: bool = True) -> str:
        """``rg -n``-style search across ``doc`` (or one ``doc_id``)."""
        import re as _re

        rx = _re.compile(pattern, _re.IGNORECASE if ignore_case else 0)
        targets = [doc_id] if doc_id is not None else sorted(doc.keys())
        out: list[str] = []
        hits = 0
        for did in targets:
            lines = doc[did].splitlines()
            for i, line in enumerate(lines):
                if rx.search(line):
                    hits += 1
                    lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                    out.extend(f"{did}:{j + 1}: {lines[j]}" for j in range(lo, hi))
                    if context:
                        out.append("--")
                    if hits >= max_hits:
                        out.append(f"[grep] stopped at {max_hits} hits; narrow the pattern")
                        return "\n".join(out)
        return "\n".join(out) if out else "[grep] no matches"

    def FINAL(answer=None, quotes=None, *, calc=None, calcs=None, template=None,
              decimals=None, classification=None, views=None):  # noqa: N802
        """Unified finalization: quoted text, source-bound calculation, page vision, or classification aggregate.

        With ``calc=``/``calcs=`` the answer text is the parent-rendered
        ``template``; the certificate carries its own source spans, so
        ``quotes`` are not needed. Wording passed any other way is refused
        rather than dropped: a judgement question answered with a bare number
        is a wrong answer, however well certified the number is.
        """
        if calc is not None and calcs is not None:
            raise ValueError("FINAL takes calc= (one result) or calcs= (several), not both")
        if calc is not None or calcs is not None:
            if template is None and answer is not None:
                raise ValueError(
                    "FINAL(calc=...) does not accept answer text: it would be discarded. Put the "
                    "sentence in template='... {value} ...' (digits only via placeholders; bind "
                    "further figures with calcs={name: id}), or omit it to submit the bare value")
            if template is not None and not isinstance(template, str):
                raise ValueError("FINAL template must be a string")
        if calc is not None:
            if template is not None:
                return FINAL_CALCS(template, {'value': calc}, decimals=decimals)
            if decimals is not None:
                return FINAL_CALCS('{value}', {'value': calc}, decimals=decimals)
            return FINAL_CALC(calc)
        if calcs is not None:
            if not isinstance(template, str):
                raise ValueError("FINAL(calcs=...) requires template=...")
            return FINAL_CALCS(template, calcs, decimals=decimals)
        if template is not None or decimals is not None:
            raise ValueError("FINAL template=/decimals= require calc= or calcs=")
        if classification is not None:
            if not isinstance(classification, dict):
                raise ValueError("FINAL(classification=...) requires a dict with table/column/operation")
            return FINAL_CLASSIFICATION(
                classification["table"], classification["column"], classification["operation"],
                classification.get("labels"),
                annotation_version=classification.get("annotation_version"),
            )
        if views is not None:
            from rnsr.env.final_answer import FinalAnswer

            _check_generation()
            view_ids = [views] if isinstance(views, str) else list(views)
            if not 1 <= len(view_ids) <= 6 or any(not isinstance(v, str) for v in view_ids):
                raise ValueError("FINAL(views=...) requires 1-6 view_page result ids")
            qlist = [quotes] if isinstance(quotes, str) else list(quotes or [])
            raise FinalAnswer(answer, is_var=False, verification={
                "check": "page_vision", "view_ids": view_ids, "quotes": qlist,
            })
        from rnsr.env.final_answer import FinalAnswer
        from rnsr.env.finalize import validate_final

        _check_generation()
        report = validate_final(answer, quotes, verifier)
        raise FinalAnswer(answer, is_var=False, verification=report)

    def FINAL_VAR(value, quotes=None):  # noqa: N802
        # Variables carry the same evidence contract as literal values.
        from rnsr.env.final_answer import FinalAnswer
        from rnsr.env.finalize import validate_final

        _check_generation()
        report = validate_final(value, quotes, verifier)
        raise FinalAnswer(value, is_var=True, verification=report)

    def FINAL_BATCH(answers, quotes=None, calcs=None, classifications=None):  # noqa: N802
        """Unified batch finalization with quotes, calculation certificates, and classification aggregates."""
        from rnsr.env.final_answer import FinalAnswer
        from rnsr.env.finalize import validate_final

        def ok_spec(v):
            if isinstance(v, str):
                return True
            if not isinstance(v, dict) or not isinstance(v.get('template'), str):
                return False
            results = v.get('results') if 'results' in v else {'value': v.get('id')}
            return (isinstance(results, dict) and results
                    and all(isinstance(k, str) and isinstance(r, str) for k, r in results.items()))

        if calcs is not None and (not isinstance(calcs, dict) or not isinstance(answers, dict)
                                  or any(not isinstance(k, str) or not ok_spec(v) for k, v in calcs.items())
                                  or set(calcs) - set(answers)):
            raise ValueError("FINAL_BATCH calcs must map question ids (present in answers) to a result id "
                             "or {'id'|'results', 'template', 'decimals'}")
        if classifications is not None and (
                not isinstance(classifications, dict) or not isinstance(answers, dict)
                or set(classifications) - set(answers)
                or set(classifications) & set(calcs or ())):
            raise ValueError("FINAL_BATCH classifications must map disjoint question ids present in answers")
        try:
            _check_generation()
            certified_qids = set(calcs or ()) | set(classifications or ())
            quoted = {q: a for q, a in answers.items() if q not in certified_qids}
            reports = validate_final(quoted, {q: v for q, v in (quotes or {}).items() if q in quoted},
                                     verifier, batch=True) if quoted else {}
            for qid, spec in (calcs or {}).items():
                if isinstance(spec, str):
                    reports[qid] = {'check': 'source_bound_calculation', 'calculation_id': spec}
                else:
                    results = spec.get('results') if 'results' in spec else {'value': spec.get('id')}
                    reports[qid] = {'check': 'source_bound_calculations', 'template': spec['template'],
                                    'results': results, 'decimals': spec.get('decimals')}
            for qid, spec in (classifications or {}).items():
                if not isinstance(spec, dict):
                    raise ValueError("classification entry must be a dict")
                args = {k: spec[k] for k in ('table', 'column', 'operation') if k in spec}
                if 'labels' in spec:
                    args['labels'] = spec['labels']
                if spec.get('annotation_version') is not None:
                    args['annotation_version'] = spec['annotation_version']
                res = child.rpc({'op': 'classification_final', **args})['result']
                answers = dict(answers)
                answers[qid] = res['answer']
                reports[qid] = {
                    'check': 'classification_aggregate', **args,
                    'annotation_version': res['verification']['classification']['annotation_version'],
                }
        except ValueError as exc:
            raise ValueError(f"FINAL_BATCH rejected: {exc}") from exc
        raise FinalAnswer(dict(answers), is_var=True, verification=reports)

    def source_number(table, rowid, column, *, unit_span=None, period_span=None):
        """Bind a numeric source cell; metadata spans are exact text, not inferred scope."""
        return child.rpc({'op': 'calculation', 'action': 'source', 'table': table,
                          'rowid': rowid, 'column': column, 'unit_span': unit_span,
                          'period_span': period_span})['result']

    def calculate(operation, operand_ids):
        """Decimal arithmetic over source/result IDs; no literal replacement operands."""
        return child.rpc({'op': 'calculation', 'action': 'compute',
                          'operation': operation, 'operand_ids': operand_ids})['result']

    def scale_10(operand_id, power):
        """Exact power-of-10 unit scaling (e.g. power=-3 converts thousands->millions or millions->billions)."""
        return child.rpc({'op': 'calculation', 'action': 'scale_10',
                          'operand_id': operand_id, 'power': power})['result']

    def view_page(
        doc_id,
        page,
        prompt="Describe all charts, figures, diagrams, logos, tables, colors, and visual elements on this page in full detail, including exact labels and numbers.",
        *,
        dpi=None,
        detail="auto",
    ):
        """Render one page of a PDF/image document in the parent and inspect it with vision.

        ``detail`` controls quality/cost: ``'fast'`` (110 DPI, fast model for triage),
        ``'auto'`` (180 DPI), or ``'high'`` (220 DPI, root model for dense charts/tables).
        Returns {'id': 'view_N', 'doc_id', 'page', 'png_sha256', 'observation', 'model'}.
        Pass views=[v['id']] to FINAL(answer, views=[v['id']]) for visual answers.
        """
        return child.rpc({'op': 'page_vision', 'doc_id': doc_id, 'page': page,
                          'prompt': prompt, 'dpi': dpi, 'detail': detail})['result']

    def view_pages(
        doc_id,
        pages,
        prompt="Briefly list every chart, figure, diagram, logo, or table visible on this page (say 'none' if text-only).",
        *,
        dpi=None,
        detail="fast",
    ):
        """Inspect 1-24 pages of ``doc_id`` in parallel in one call.

        Use ``detail='fast'`` to scan candidate pages quickly, then follow up on
        the 1-2 matching pages with ``view_page(doc_id, page, ..., detail='high')``.
        """
        return child.rpc({'op': 'page_vision_batch', 'doc_id': doc_id,
                          'pages': list(pages), 'prompt': prompt, 'dpi': dpi,
                          'detail': detail})['result']

    def search_pages(query, doc_id=None, k=5):
        """Multimodal visual page search over rendered PDF page images.

        Returns top-k [{'doc_id': ..., 'page': int, 'score': float}] directly
        for charts, figures, diagrams, logos, and visual tables (cached once per
        corpus in <corpus>.vec.db). Follow up with view_page(..., detail='high').
        """
        return child.rpc({'op': 'search_pages', 'query': query,
                          'doc_id': doc_id, 'k': k})['result']

    def view_region(
        doc_id,
        page,
        bbox=None,
        prompt="Read every label, title, caption, axis tick, legend entry, and number in this cropped figure in full detail.",
        *,
        fig_idx=None,
        dpi=300,
        grid=False,
        detail="high",
        pad=0.03,
    ):
        """Render a high-DPI crop of one chart/figure/panel on ``page`` (by normalized
        ``bbox=(x0, y0, x1, y1)`` in [0, 1] or ``fig_idx=N`` from the ``figures`` table).

        Set ``grid=True`` on dense bar/line charts to overlay subtle coordinate guide
        lines for tracing data points straight to axis ticks. Returns a parent ``view_N``
        handle usable in ``FINAL(answer, views=[v['id']])``.
        """
        return child.rpc({'op': 'page_vision_region', 'doc_id': doc_id, 'page': page,
                          'bbox': list(bbox) if bbox is not None else None,
                          'fig_idx': fig_idx, 'prompt': prompt, 'dpi': dpi,
                          'grid': grid, 'detail': detail, 'pad': pad})['result']

    def compare_pages(items, prompt, *, dpi=180, detail="high"):
        """Inspect 2-6 pages or figure crops side-by-side in ONE multi-image vision call.

        Each item is ``(doc_id, page)`` or ``{'doc_id': ..., 'page': ..., 'fig_idx': N}``
        (or ``'bbox': (x0,y0,x1,y1)``). Ideal for comparing logos, colors, or charts
        across slides/pages directly without relying on text summaries. Returns a
        parent ``view_N`` handle usable in ``FINAL(answer, views=[v['id']])``.
        """
        norm = [list(x) if isinstance(x, tuple) else x for x in items]
        return child.rpc({'op': 'page_vision_compare', 'items': norm,
                          'prompt': prompt, 'dpi': dpi, 'detail': detail})['result']

    def table_groups(min_overlap: float = 0.75) -> list[dict]:
        """Cluster extracted tables by normalized non-annotation header similarity.

        Lets the controller discover multi-layout table families (e.g. invoices
        across several vendor formats) in one call instead of scanning hundreds
        of manifest_tables entries manually.
        """
        groups: list[dict] = []
        for entry in manifest.get("tables", []):
            cols = sorted({
                c["name"].lower() for c in entry.get("schema", [])
                if not c.get("annotation") and not str(c.get("name", "")).endswith("__raw")
            })
            col_set = set(cols)
            placed = False
            for grp in groups:
                gset = grp["_col_set"]
                union = col_set | gset
                overlap = (len(col_set & gset) / len(union)) if union else 1.0
                if overlap >= min_overlap:
                    grp["tables"].append(entry["table_name"])
                    grp["total_rows"] += int(entry.get("n_rows") or 0)
                    grp["_col_set"] = gset | col_set
                    placed = True
                    break
            if not placed:
                groups.append({
                    "columns": cols,
                    "tables": [entry["table_name"]],
                    "total_rows": int(entry.get("n_rows") or 0),
                    "_col_set": set(cols),
                })
        groups.sort(key=lambda g: (-len(g["tables"]), -g["total_rows"]))
        return [
            {
                "group_id": f"g{idx}",
                "columns": sorted(g["_col_set"]),
                "n_tables": len(g["tables"]),
                "total_rows": g["total_rows"],
                "tables": g["tables"],
            }
            for idx, g in enumerate(groups, 1)
        ]

    def aggregate(operation, rows=None, *, selection=None, selection_sql=None, column=None,
                  text_spans=None):
        """One parent certificate for sum/count/mean/min/max over an exact set of
        source rows and/or prose spans; no operand cap. Pass ``selection_sql``
        (returning (table_name, rowid[, column]), (doc_id, char_start, char_end),
        or 4-column ('cell'|'text', ...)) and optionally ``text_spans`` for
        documents without extracted tables."""
        norm_spans = (None if text_spans is None
                      else [list(s) if isinstance(s, tuple) else s for s in text_spans])
        return child.rpc({'op': 'calculation', 'action': 'aggregate', 'operation': operation,
                          'rows': None if rows is None else [list(r) if isinstance(r, tuple) else r for r in rows],
                          'selection': selection, 'selection_sql': selection_sql, 'column': column,
                          'text_spans': norm_spans})['result']

    def source_text_number(doc_id, char_start, char_end, *, unit_span=None, period_span=None):
        return child.rpc({'op': 'calculation', 'action': 'source_text', 'doc_id': doc_id,
                          'char_start': char_start, 'char_end': char_end,
                          'unit_span': unit_span, 'period_span': period_span})['result']

    def calculate_financial(metric, inputs, *, convention):
        return child.rpc({'op': 'calculation', 'action': 'financial', 'metric': metric,
                          'inputs': inputs, 'convention': convention})['result']

    def calculation(result_id):
        return child.rpc({'op': 'calculation', 'action': 'get',
                          'record_id': result_id})['result']

    def FINAL_CALC(result_id):  # noqa: N802
        """The parent resolves this result again before accepting the final answer."""
        from rnsr.env.final_answer import FinalAnswer

        result = calculation(result_id)
        raise FinalAnswer(result['value'], is_var=True,
                          verification={'check': 'source_bound_calculation',
                                        'calculation_id': result_id})

    def calculate_metric():
        """Execute the exact caller-issued metric contract, when configured."""
        return child.rpc({'op': 'calculation', 'action': 'metric'})['result']

    def FINAL_CALCS(template, results, *, decimals=None):  # noqa: N802
        from rnsr.env.final_answer import FinalAnswer

        arguments = {'template': template, 'results': results, 'decimals': decimals}
        result = child.rpc({'op': 'calculation', 'action': 'render', **arguments})['result']
        raise FinalAnswer(result[0], is_var=True,
                          verification={'check': 'source_bound_calculations', **arguments})

    return {
        "db": conn,
        "doc": doc,
        "ls": ls,
        "grep": grep,
        "read": read,
        "manifest": manifest,
        "semantic_annotate": semantic_annotate,
        "semantic_classify": semantic_classify,
        "classification_counts": classification_counts,
        "FINAL_CLASSIFICATION": FINAL_CLASSIFICATION,
        "search": ladder.search,
        "verify": verifier.verify,
        "source_context": doc.context,
        "schema_map": schema_map,
        "table_groups": table_groups,
        "FINAL_VAR": FINAL_VAR,
        "FINAL": FINAL,  # overrides the unverified classic-mode FINAL
        "FINAL_BATCH": FINAL_BATCH,  # ditto, with per-field quote checks
        "source_number": source_number,
        "source_text_number": source_text_number,
        "calculate": calculate,
        "scale_10": scale_10,
        "view_page": view_page,
        "view_pages": view_pages,
        "view_region": view_region,
        "compare_pages": compare_pages,
        "search_pages": search_pages,
        "aggregate": aggregate,
        "calculate_financial": calculate_financial,
        "calculation": calculation,
        "FINAL_CALC": FINAL_CALC,
        "FINAL_CALCS": FINAL_CALCS,
        "calculate_metric": calculate_metric,
        "metric_contract": init_msg.get("metric_contract"),
    }
