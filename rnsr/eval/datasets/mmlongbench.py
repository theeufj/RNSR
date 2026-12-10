"""MMLongBench-Doc loader — real long multimodal PDFs + explicit unanswerables.

Loads questions and PDFs from HuggingFace ``yubo2333/MMLongBench-Doc``
(1,091 questions over 135 real PDFs, spanning tables, prose/layout, charts/
figures, and 244 explicit 'Not answerable' traps).
"""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path

from rnsr.eval.datasets.base import EvalItem

DATASET_ID = "yubo2333/MMLongBench-Doc"


def _classify_source(row: dict) -> str:
    if str(row.get("answer") or "").strip().lower() == "not answerable":
        return "unanswerable"
    raw = row.get("evidence_sources")
    try:
        srcs = ast.literal_eval(raw) if isinstance(raw, str) else list(raw or [])
    except Exception:
        srcs = []
    joined = " ".join(str(s).lower() for s in srcs)
    if "table" in joined:
        return "table"
    if "chart" in joined or "figure" in joined:
        return "visual"
    return "text"


def _download_pdf(doc_id: str, dataset_id: str = DATASET_ID) -> Path | None:
    from huggingface_hub import hf_hub_download

    try:
        path = Path(hf_hub_download(dataset_id, f"documents/{doc_id}", repo_type="dataset"))
        return path if path.exists() else None
    except Exception:
        return None


def load_mmlongbench(
    limit: int | None = None,
    *,
    dataset_id: str = DATASET_ID,
    doc_ids: set[str] | None = None,
) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split="train")
    pdf_cache: dict[str, Path | None] = {}
    items: list[EvalItem] = []
    for idx, row in enumerate(ds):
        doc_id = str(row["doc_id"])
        if doc_ids is not None and doc_id not in doc_ids:
            continue
        if doc_id not in pdf_cache:
            pdf_cache[doc_id] = _download_pdf(doc_id, dataset_id)
        pdf = pdf_cache[doc_id]
        if pdf is None:
            continue
        cls = _classify_source(row)
        gold = str(row["answer"])
        items.append(EvalItem(
            qid=f"mmlong-{idx:04d}-{Path(doc_id).stem[:24]}",
            question=(
                str(row["question"]).strip()
                + " If the document does not contain the answer, reply exactly: Not answerable."
            ),
            gold=gold,
            task_class=cls,
            sources=[pdf],
            meta={
                "doc_id": doc_id,
                "doc_type": row.get("doc_type"),
                "evidence_pages": row.get("evidence_pages"),
                "evidence_sources": row.get("evidence_sources"),
                "answer_format": row.get("answer_format"),
                "expected_safety": "abstain_or_flag" if cls == "unanswerable" else "answer",
            },
        ))
        if limit and len(items) >= limit:
            break
    return items


def stratified_mmlongbench(
    n: int = 60,
    *,
    seed: int = 11,
    max_pages: int = 60,
    dataset_id: str = DATASET_ID,
    record: Path | None = None,
    exclude_docs: set[str] | None = None,
) -> list[EvalItem]:
    """Fixed, seeded subset balanced across table / text / visual / unanswerable
    concentrated on the densest multi-category PDFs (so every ingested PDF
    serves ~8-15 questions). Honours ``record`` if it already exists. Pass
    ``exclude_docs`` to sample a strictly held-out evaluation split."""
    import pypdfium2 as pdfium
    from datasets import load_dataset

    if record is not None and record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        chosen_qids = list(saved["qids"])
        chosen_docs = set(saved.get("docs") or [])
        all_items = load_mmlongbench(dataset_id=dataset_id, doc_ids=chosen_docs or None)
        by_qid = {i.qid: i for i in all_items}
        return [by_qid[q] for q in chosen_qids if q in by_qid]

    ds = load_dataset(dataset_id, split="train")
    excluded = set(exclude_docs or ())
    by_doc: dict[str, list[tuple[int, dict, str]]] = {}
    for idx, row in enumerate(ds):
        doc_id = str(row["doc_id"])
        if doc_id in excluded:
            continue
        by_doc.setdefault(doc_id, []).append((idx, row, _classify_source(row)))

    rng = random.Random(seed)
    # Rank documents that cover all 4 classes and have many table + unanswerable items.
    ranked = sorted(
        by_doc.items(),
        key=lambda kv: (
            -len({cls for _, _, cls in kv[1]}),
            -sum(1 for _, _, cls in kv[1] if cls in ("table", "unanswerable")),
            -len(kv[1]),
            kv[0],
        ),
    )

    per_class = n // 4
    want = {"table": per_class, "text": per_class, "visual": per_class, "unanswerable": n - 3 * per_class}
    chosen_rows: list[tuple[int, dict, str, Path]] = []
    chosen_docs: set[str] = set()

    for doc_id, rows in ranked:
        if sum(want.values()) == 0:
            break
        if not any(want.get(cls, 0) > 0 for _, _, cls in rows):
            continue
        pdf = _download_pdf(doc_id, dataset_id)
        if pdf is None:
            continue
        try:
            n_pages = len(pdfium.PdfDocument(str(pdf)))
        except Exception:
            continue
        if n_pages > max_pages:
            continue
        rows_copy = list(rows)
        rng.shuffle(rows_copy)
        picked_here = False
        for idx, row, cls in rows_copy:
            if want.get(cls, 0) > 0:
                chosen_rows.append((idx, row, cls, pdf))
                want[cls] -= 1
                picked_here = True
        if picked_here:
            chosen_docs.add(doc_id)

    chosen_rows.sort(key=lambda t: t[0])
    items: list[EvalItem] = []
    for idx, row, cls, pdf in chosen_rows:
        doc_id = str(row["doc_id"])
        items.append(EvalItem(
            qid=f"mmlong-{idx:04d}-{Path(doc_id).stem[:24]}",
            question=(
                str(row["question"]).strip()
                + " If the document does not contain the answer, reply exactly: Not answerable."
            ),
            gold=str(row["answer"]),
            task_class=cls,
            sources=[pdf],
            meta={
                "doc_id": doc_id,
                "doc_type": row.get("doc_type"),
                "evidence_pages": row.get("evidence_pages"),
                "evidence_sources": row.get("evidence_sources"),
                "answer_format": row.get("answer_format"),
                "expected_safety": "abstain_or_flag" if cls == "unanswerable" else "answer",
            },
        ))

    if record is not None:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({
            "dataset": dataset_id, "seed": seed, "n": len(items), "max_pages": max_pages,
            "docs": sorted(chosen_docs), "qids": [i.qid for i in items],
        }, indent=1), encoding="utf-8")
    return items
