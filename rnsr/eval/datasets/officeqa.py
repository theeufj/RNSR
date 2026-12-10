"""Databricks OfficeQA Pro / Pro V2 loader (enterprise multi-doc grounded reasoning).

Hosted on Hugging Face as gated datasets (``databricks/officeqa`` and
``databricks/officeqa-pro-v2``). Requires accepting the license on Hugging Face
and setting ``HF_TOKEN`` in the environment (or running ``huggingface-cli login``).
"""

from __future__ import annotations

import os
from pathlib import Path

from rnsr.eval.datasets.base import EvalItem

PRO_DATASET_ID = "databricks/officeqa"
PRO_V2_DATASET_ID = "databricks/officeqa-pro-v2"


def load_officeqa(
    split_name: str = "pro",
    *,
    limit: int | None = None,
    use_pdfs: bool = True,
) -> list[EvalItem]:
    """Load Databricks OfficeQA Pro (N=133) or Pro V2 (N=90) questions and referenced docs."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    if split_name == "pro-v2":
        repo_id = PRO_V2_DATASET_ID
        data_file = "officeqa_pro_v2.csv"
        prefix = "pdfs" if use_pdfs else "parsed_corpus/jsons"
        ext = ".pdf" if use_pdfs else ".json"
    else:
        repo_id = PRO_DATASET_ID
        data_file = "officeqa_pro.csv" if split_name == "pro" else "officeqa_full.csv"
        prefix = "treasury_bulletin_pdfs" if use_pdfs else "treasury_bulletins_parsed/transformed"
        ext = ".pdf" if use_pdfs else ".txt"

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        ds = load_dataset(repo_id, data_files=data_file, split="train", token=token)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load gated Hugging Face dataset '{repo_id}'. Accept its license at "
            f"https://huggingface.co/datasets/{repo_id} and set HF_TOKEN in .env."
        ) from exc

    items: list[EvalItem] = []
    file_cache: dict[str, Path] = {}
    for idx, row in enumerate(ds):
        if limit and len(items) >= limit:
            break
        raw_files = str(row.get("source_files") or "").strip()
        stems = [Path(s.strip()).stem for s in raw_files.replace(";", ",").split(",") if s.strip()]
        sources: list[Path] = []
        for stem in stems:
            fname = f"{prefix}/{stem}{ext}"
            if fname not in file_cache:
                file_cache[fname] = Path(
                    hf_hub_download(repo_id, fname, repo_type="dataset", token=token)
                )
            sources.append(file_cache[fname])
        if not sources:
            continue
        qid = str(row.get("uid") or row.get("id") or f"officeqa-{split_name}-{idx:04d}")
        items.append(EvalItem(
            qid=qid,
            question=str(row["question"]).strip(),
            gold=str(row["answer"]).strip(),
            task_class="multi-doc-financial",
            sources=sources,
            meta={"source_files": stems, "difficulty": row.get("difficulty")},
        ))
    return items
