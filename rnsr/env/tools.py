"""Builds the preloaded docdb namespace inside the sandbox child (spec §4).

    db                 sqlite3 connection (rw; source data trigger-frozen)
    doc                dict: doc_id -> full raw text
    manifest           dict form of the manifest
    semantic_annotate  batched sub-LM pass writing a real column (§4.1)
    search             the tiered ladder (§5)
    verify             exact quote matching (§6)
    schema_map         cross-table column-correspondence proposals (§9)

llm_query/llm_map/FINAL/FINAL_VAR are installed by the child itself.
"""

from __future__ import annotations

import base64
import json


def _resolve_providers(conn, init_msg: dict):
    """Pick the rung 2/4 index providers, falling back to the in-artifact
    defaults if a configured sidecar index was never built. A missing sidecar
    must degrade to FTS5/sqlite-vec, never to an error inside the sandbox."""
    from rnsr.db import providers

    text = None
    vector = None
    name = init_msg.get("text_index", "fts5")
    if name and name != "fts5":
        candidate = providers.get_text_index(name)
        if candidate.ready(conn):
            text = candidate
    name = init_msg.get("vector_index", "sqlite_vec")
    if name and name != "sqlite_vec":
        candidate = providers.get_vector_index(name)
        if candidate.ready(conn):
            vector = candidate
    return text, vector


def _resolve_toc(conn, init_msg: dict):
    if not init_msg.get("route_regions"):
        return None
    from rnsr.env.toc import Toc

    toc = Toc(conn)
    return toc if toc.ready() else None


def build_namespace(corpus_db: str, child, init_msg: dict) -> dict:
    from rnsr.db.artifact import CorpusDB
    from rnsr.db.artifact import connect as artifact_connect
    from rnsr.env.annotate import Annotator
    from rnsr.env.search import Ladder
    from rnsr.env.verify import Verifier

    with CorpusDB(corpus_db, mode="ro") as ro:
        manifest = ro.manifest_dict()

    # rw for annotations; triggers guard sources. busy_timeout matters here
    # because an index build may be running against the same artifact.
    conn = artifact_connect(corpus_db)
    from rnsr.env.lazydoc import LazyDoc

    doc = LazyDoc(conn, cache_bytes=init_msg.get("doc_cache_bytes",
                                                 256 * 1024 * 1024))

    text_provider, vector_provider = _resolve_providers(conn, init_msg)
    toc = _resolve_toc(conn, init_msg)
    verifier = Verifier(doc)
    ladder = Ladder(
        conn=conn, doc=doc, manifest=manifest, rpc=child.rpc,
        expansion_max_rounds=init_msg.get("expansion_max_rounds", 3),
        use_cells=init_msg.get("rung0_use_cells", True),
        text_provider=text_provider,
        vector_provider=vector_provider,
        toc=toc,
        route_regions=init_msg.get("route_regions", 0),
    )
    annotator = Annotator(
        conn, child.rpc,
        char_budget=init_msg.get("sub_call_char_budget", 200_000),
        default_batch_size=init_msg.get("annotate_batch_size", 40),
    )

    def semantic_annotate(table, new_col, prompt, *, where=None, batch_size=None,
                          model="sub", force=False, votes=1):
        return annotator.annotate(table, new_col, prompt, where=where,
                                  batch_size=batch_size, model=model, force=force,
                                  votes=votes)

    def schema_map(table_a: str, table_b: str) -> list[dict]:
        """Sub-LM *proposals* for column correspondences — never auto-applied."""
        def describe(name: str) -> str:
            t = next((t for t in manifest.get("tables", [])
                      if t["table_name"] == name), None)
            cols = [c["name"] for c in (t or {}).get("schema", [])]
            rows = conn.execute(
                f'SELECT * FROM "{name}" LIMIT 3'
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

    def provenance(doc_id=None, page=None, chunk_id=None, table=None, rowid=None,
                   char_start=None, char_end=None) -> dict:
        """Where did this come from? Resolves any hit back to its source.

        Pass whatever a hit carries (chunk_id, or table+rowid, or doc_id+page)
        and get the source document's path and sha256, the page, and whether a
        retained page image exists to look at.
        """
        from rnsr.db import media as media_mod

        return media_mod.provenance(conn, doc_id=doc_id, page=page, chunk_id=chunk_id,
                                    table=table, rowid=rowid, char_start=char_start,
                                    char_end=char_end)

    def page_image(doc_id: str, page: int) -> bytes | None:
        """The retained render of a page, or None if it was not kept."""
        from rnsr.db import media as media_mod

        return media_mod.page_image(conn, doc_id, page)

    def reinspect(doc_id: str, page: int, prompt: str) -> str:
        """Re-read a retained page image with the vision model.

        The check that was impossible before page images were retained: when a
        transcribed figure looks wrong, look at the actual page instead of
        trusting the ingest-time transcription.
        """
        from rnsr.db import media as media_mod

        png = media_mod.page_image(conn, doc_id, page)
        if png is None:
            return (f"NO_IMAGE: no retained page image for {doc_id} page {page}. "
                    "Only pages transcribed by the vision model at ingest are "
                    "retained; text-layer pages resolve through doc text instead.")
        return child.rpc({"op": "vision", "prompt": prompt,
                          "image_b64": base64.b64encode(png).decode()})["text"]

    rejections = {"n": 0}

    def FINAL(answer, quotes=None):  # noqa: N802 — spec-mandated name
        """Docdb FINAL enforces §6: answers carry quotes, verified by code.

        A FINAL whose quotes fail verification raises — the failure report
        becomes the loop observation instead of an accepted answer. To
        prevent rejection death-spirals (seen live: 20 iterations of quote
        retries), the third attempt is accepted with the failed verification
        recorded rather than blocked again.
        """
        from rnsr.env.sandbox_child import _FinalAnswer

        report = verifier.verify(str(answer), quotes or [])
        if report["passed"] and quotes:
            raise _FinalAnswer(answer, is_var=False, verification=report)

        rejections["n"] += 1
        if rejections["n"] >= 3:   # stop the spiral; record the failure
            raise _FinalAnswer(answer, is_var=False, verification=report)
        if not quotes:
            raise ValueError(
                "FINAL(answer, quotes=[...]) requires 1-3 short verbatim "
                "quotes from the source supporting the answer (copy exactly "
                "from search hits or doc text). For a purely computed value "
                "from SQL, return the variable with FINAL_VAR(...) instead."
            )
        failed = [q["quote"] for q in report["quotes"] if not q["matched"]]
        raise ValueError(
            f"FINAL rejected — these quotes do not match the source text "
            f"(after normalization): {failed}. Copy the document text "
            "verbatim, or reconsider the answer."
        )

    def FINAL_BATCH(answers, quotes=None):  # noqa: N802
        """Batched FINAL: one dict of question_id -> answer for a multi-
        question task. Quotes are optional per field ({qid: ["...", ...]});
        provided quotes are verified like FINAL's, and failures reject the
        whole batch back to the loop (same 3-strike anti-spiral as FINAL).
        """
        from rnsr.env.sandbox_child import _FinalAnswer

        if not isinstance(answers, dict):
            raise ValueError(
                "FINAL_BATCH(answers) takes a dict mapping question id -> "
                "answer, e.g. FINAL_BATCH({'q001': 'yes', 'q002': '42'})"
            )
        reports: dict = {}
        failed: dict = {}
        for qid, qs in (quotes or {}).items():
            if not qs:
                continue
            report = verifier.verify(str(answers.get(qid, "")), list(qs))
            reports[qid] = report
            bad = [q["quote"] for q in report["quotes"] if not q["matched"]]
            if bad:
                failed[qid] = bad
        if not failed:
            raise _FinalAnswer(dict(answers), is_var=True,
                               verification=reports or None)
        rejections["n"] += 1
        if rejections["n"] >= 3:   # stop the spiral; record the failures
            raise _FinalAnswer(dict(answers), is_var=True, verification=reports)
        raise ValueError(
            "FINAL_BATCH rejected — quotes do not match the source text "
            f"(after normalization) for: {failed}. Copy the document text "
            "verbatim for those fields, or reconsider their answers."
        )

    namespace = {
        "db": conn,
        "doc": doc,
        "manifest": manifest,
        "semantic_annotate": semantic_annotate,
        "search": ladder.search,
        "verify": verifier.verify,
        "schema_map": schema_map,
        "provenance": provenance,
        "page_image": page_image,
        "reinspect": reinspect,
        "FINAL": FINAL,  # overrides the unverified classic-mode FINAL
        "FINAL_BATCH": FINAL_BATCH,  # ditto, with per-field quote checks
    }
    if toc is not None:
        namespace["route"] = toc.route
        namespace["toc"] = toc
    return namespace
