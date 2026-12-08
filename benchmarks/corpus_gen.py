"""Synthetic corpus generator for scale benchmarks.

The largest real artifact in runs/ is 85 documents / 727 chunks — three
orders of magnitude short of the plan's 100k-document envelope. This
builds schema-identical corpora at arbitrary scale by driving the *real*
ingest code (chunk_document, build_data_table, write_table_manifest,
populate_fts), skipping only PDF parsing. A corpus produced here is
indistinguishable to the query side from one produced by ``rnsr ingest``.

Two properties make the corpora useful rather than merely large:

* Topic structure. Each document belongs to a topic whose vocabulary and
  section headings differ, so heading_path is meaningful (Stage 3 routing)
  and embeddings have real cluster structure instead of uniform noise.
* Planted needles. A known subset of documents carries a unique token and
  a unique numeric value, written to a sidecar JSON, so retrieval recall
  is measurable rather than guessed.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from rnsr.db import cells as cells_mod
from rnsr.db import fts, schema
from rnsr.db.artifact import CorpusDB
from rnsr.ingest.chunk import chunk_document
from rnsr.ingest.manifest import write_table_manifest
from rnsr.ingest.model import Element, ParsedDocument, RawTable
from rnsr.ingest.tables import build_data_table
from rnsr.ingest.validate import GroupResult, TableValidation

TOPICS: dict[str, dict] = {
    "leases": {
        "sections": ["Premises and Term", "Rent and Outgoings", "Make Good",
                     "Assignment and Subletting"],
        "vocab": ["lessee", "lessor", "premises", "rental", "outgoings", "make good",
                  "commencement", "holdover", "bond", "rectification"],
        "table": ("Rent Schedule", ["period", "base_rent", "outgoings", "total"]),
    },
    "employment": {
        "sections": ["Position and Duties", "Remuneration", "Leave Entitlements",
                     "Termination"],
        "vocab": ["employee", "employer", "remuneration", "superannuation", "notice",
                  "restraint", "annual leave", "probation", "redundancy", "bonus"],
        "table": ("Remuneration Summary", ["role", "base_salary", "super", "package"]),
    },
    "financial": {
        "sections": ["Revenue", "Operating Expenses", "Segment Results",
                     "Capital Expenditure"],
        "vocab": ["revenue", "margin", "amortisation", "segment", "receivables",
                  "goodwill", "impairment", "capex", "ebitda", "provision"],
        "table": ("Segment Results", ["segment", "revenue", "expenses", "result"]),
    },
    "construction": {
        "sections": ["Scope of Works", "Variations", "Practical Completion",
                     "Defects Liability"],
        "vocab": ["contractor", "principal", "variation", "practical completion",
                  "defects", "retention", "milestone", "subcontractor", "delay",
                  "liquidated damages"],
        "table": ("Variation Register", ["variation_no", "amount", "approved", "total"]),
    },
    "insurance": {
        "sections": ["Insured Risks", "Exclusions", "Claims Procedure", "Excess"],
        "vocab": ["insured", "insurer", "premium", "excess", "exclusion", "indemnity",
                  "policy period", "subrogation", "claim", "endorsement"],
        "table": ("Policy Limits", ["cover", "limit", "excess", "premium"]),
    },
}

_SENTENCES = [
    "The {a} acknowledges that the {b} shall be calculated in accordance with clause {n}.",
    "Any {a} arising under this agreement must be notified in writing within {n} days.",
    "The parties agree that {b} for the period was ${amount} inclusive of {a}.",
    "Nothing in this clause limits the obligation of the {a} to maintain {b}.",
    "Where a {a} is disputed, the {b} nominated under clause {n} determines the amount.",
    "The {b} was reviewed and no adjustment to the {a} was considered necessary.",
]


@dataclass
class Needle:
    doc_id: str
    token: str
    numeric: float
    table_name: str | None
    query: str
    topic: str


@dataclass
class GeneratedCorpus:
    path: Path
    n_docs: int
    n_chunks: int
    n_tables: int
    n_pages: int
    total_chars: int
    needles: list[Needle] = field(default_factory=list)
    build_seconds: float = 0.0

    def summary(self) -> dict:
        return {
            "path": str(self.path),
            "n_docs": self.n_docs,
            "n_chunks": self.n_chunks,
            "n_tables": self.n_tables,
            "n_pages": self.n_pages,
            "total_chars": self.total_chars,
            "n_needles": len(self.needles),
            "build_seconds": round(self.build_seconds, 2),
            "size_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }


def _prose(rng: random.Random, topic: dict, n: int) -> list[str]:
    vocab = topic["vocab"]
    out = []
    for _ in range(n):
        tmpl = rng.choice(_SENTENCES)
        out.append(tmpl.format(a=rng.choice(vocab), b=rng.choice(vocab),
                               n=rng.randint(2, 40), amount=f"{rng.randint(1000, 999999):,}"))
    return out


def _make_document(idx: int, topic_name: str, topic: dict, rng: random.Random, *,
                   pages: int, tables: int, paras_per_page: int,
                   needle: Needle | None) -> ParsedDocument:
    doc_id = f"doc_{idx:06d}_{topic_name}"
    elements: list[Element] = []
    for page in range(1, pages + 1):
        section = topic["sections"][(page - 1) % len(topic["sections"])]
        elements.append(Element("heading", f"{section} (page {page})", page,
                                heading_level=1 if page == 1 else 2))
        for para in _prose(rng, topic, paras_per_page):
            elements.append(Element("text", para, page))
        if needle is not None and page == 1 + (pages // 2):
            elements.append(Element(
                "text",
                f"The reconciliation reference for this matter is {needle.token} "
                f"and the agreed settlement amount was ${needle.numeric:,.2f}.",
                page))

    raw_tables: list[RawTable] = []
    caption, header = topic["table"]
    for t in range(tables):
        page = min(pages, 1 + t)
        rows: list[list[str | None]] = []
        for r in range(rng.randint(4, 12)):
            first = f"{topic['sections'][r % len(topic['sections'])]} {r + 1}"
            a = rng.randint(1000, 500000)
            b = rng.randint(100, 50000)
            rows.append([first, f"{a:,}", f"{b:,}", f"{a + b:,}"])
        if needle is not None and t == 0:
            rows.append([needle.token, f"{needle.numeric:,.2f}", "0", f"{needle.numeric:,.2f}"])
        raw_tables.append(RawTable(page=page, header=list(header), rows=rows,
                                   extractor="synthetic", caption=f"{caption} {t + 1}"))

    text = "\n".join(e.text for e in elements)
    return ParsedDocument(
        doc_id=doc_id,
        source_path=f"synthetic://{topic_name}/{doc_id}.pdf",
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        n_pages=pages,
        parser="synthetic",
        elements=elements,
        tables=raw_tables,
    )


def _perfect_validation() -> TableValidation:
    """Synthetic tables sum correctly by construction; skip the real checker
    (running it 200k times would dominate generation time)."""
    checks = {
        "arithmetic": GroupResult(applicable=1, passed=1),
        "structural": GroupResult(applicable=1, passed=1),
        "prose": GroupResult(),
    }
    return TableValidation(confidence=1.0, checks=checks, style_overrides={})


def generate(
    out_db: str | Path,
    *,
    n_docs: int = 100,
    pages_per_doc: int = 4,
    tables_per_doc: int = 2,
    paras_per_page: int = 6,
    needle_every: int = 25,
    seed: int = 42,
    chunk_chars: int = 1500,
    chunk_overlap: int = 200,
    progress_every: int = 1000,
    build_cells: bool = False,
    log=print,
) -> GeneratedCorpus:
    """Build a synthetic corpus.db through the real ingest write path.

    `build_cells=False` reproduces the pre-upgrade artifact, so the same
    corpus can be measured before and after ``rnsr upgrade``.
    """
    import time

    out_db = Path(out_db)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_db.with_suffix(out_db.suffix + ".building")
    tmp.unlink(missing_ok=True)
    out_db.unlink(missing_ok=True)

    started = time.perf_counter()
    rng = random.Random(seed)
    topic_names = list(TOPICS)
    corpus = CorpusDB.create(tmp)
    conn = corpus.conn
    conn.execute("PRAGMA synchronous=OFF")   # bulk build; the rename is the barrier
    if build_cells:
        cells_mod.create_cells(conn)

    needles: list[Needle] = []
    n_chunks = n_tables = n_pages = total_chars = 0
    try:
        for idx in range(n_docs):
            topic_name = topic_names[idx % len(topic_names)]
            topic = TOPICS[topic_name]
            needle: Needle | None = None
            if needle_every and idx % needle_every == 0:
                token = f"ZQX-{idx:06d}-{rng.randint(1000, 9999)}"
                needle = Needle(
                    doc_id=f"doc_{idx:06d}_{topic_name}",
                    token=token,
                    numeric=round(rng.uniform(10_000, 9_999_999), 2),
                    table_name=None,
                    query=f"What is the settlement amount for reference {token}?",
                    topic=topic_name,
                )

            parsed = _make_document(idx, topic_name, topic, rng, pages=pages_per_doc,
                                    tables=tables_per_doc, paras_per_page=paras_per_page,
                                    needle=needle)
            pages, chunks = chunk_document(parsed, chunk_chars=chunk_chars,
                                           overlap=chunk_overlap)
            conn.execute(
                "INSERT INTO documents (doc_id, source_path, sha256, n_pages, "
                "parser, ingested_at) VALUES (?,?,?,?,?,?)",
                (parsed.doc_id, parsed.source_path, parsed.sha256, parsed.n_pages,
                 parsed.parser, datetime.now(UTC).isoformat()),
            )
            conn.executemany(
                "INSERT INTO doc_text VALUES (?,?,?,?,?)",
                [(parsed.doc_id, p.page, p.char_start, p.char_end, p.text) for p in pages],
            )
            conn.executemany(
                "INSERT INTO chunks (doc_id, page, char_start, char_end, heading_path, text) "
                "VALUES (?,?,?,?,?,?)",
                [(parsed.doc_id, c.page, c.char_start, c.char_end, c.heading_path, c.text)
                 for c in chunks],
            )
            n_chunks += len(chunks)
            n_pages += len(pages)
            total_chars += sum(len(p.text) for p in pages)

            for seq, raw in enumerate(parsed.tables, start=1):
                built = build_data_table(conn, parsed.doc_id, seq, raw)
                stats = None
                if build_cells:
                    cells_mod.index_table(conn, built.name, parsed.doc_id)
                    stats = cells_mod.column_stats(conn, built.name)
                _write_manifest_row(conn, built, stats)
                n_tables += 1
                if needle is not None and seq == 1:
                    needle.table_name = built.name
            if needle is not None:
                needles.append(needle)

            if progress_every and (idx + 1) % progress_every == 0:
                conn.commit()
                log(f"  {idx + 1}/{n_docs} docs · {n_chunks} chunks · {n_tables} tables")

        fts.populate_fts(conn)
        if build_cells:
            cells_mod.rebuild_fts(conn)
        _write_corpus_manifest(corpus, n_docs)
        schema.finalize_corpus(conn)
        conn.commit()
        corpus.close()
        tmp.rename(out_db)
    except BaseException:
        corpus.close()
        tmp.unlink(missing_ok=True)
        raise

    result = GeneratedCorpus(
        path=out_db, n_docs=n_docs, n_chunks=n_chunks, n_tables=n_tables,
        n_pages=n_pages, total_chars=total_chars, needles=needles,
        build_seconds=time.perf_counter() - started,
    )
    needle_path = out_db.with_suffix(".needles.json")
    needle_path.write_text(json.dumps(
        {"corpus": str(out_db), "needles": [n.__dict__ for n in needles]}, indent=2))
    return result


def _write_manifest_row(conn: sqlite3.Connection, built, stats: dict | None = None) -> None:
    write_table_manifest(conn, built, _perfect_validation(), "trusted", stats=stats)


def _write_corpus_manifest(corpus: CorpusDB, n_docs: int) -> None:
    conn = corpus.conn
    n_chunks, total_chars = conn.execute(
        "SELECT count(*), coalesce(sum(char_end - char_start), 0) FROM chunks"
    ).fetchone()
    corpus.manifest_set("chunk_stats", {"n_chunks": n_chunks, "total_chars": total_chars})
    corpus.manifest_set("untrusted_tables", [])
    corpus.manifest_set("versions", {"rnsr": "synthetic", "parser": "synthetic"})
    # documents is deliberately NOT inlined for large corpora: at 100k docs the
    # manifest JSON alone would dwarf the prompt budget (the Stage 3 problem).
    if n_docs <= 2000:
        corpus.manifest_set("documents", [
            dict(r) for r in conn.execute(
                "SELECT doc_id, source_path, n_pages, parser FROM documents ORDER BY doc_id")
        ])
    else:
        corpus.manifest_set("documents_note",
                            f"{n_docs} documents; query the documents table directly")


# --- synthetic embeddings -------------------------------------------------

def topic_embedder(dim: int = 256, *, noise_norm: float = 0.55,
                   section_norm: float = 0.45, seed: int = 7):
    """Deterministic embed_fn with realistic hierarchical cluster structure.

    Geometry matters more than it looks. Real text embeddings have low
    intrinsic dimensionality — strong local structure — which is why graph
    indexes like HNSW work on them at all. Perturbing a unit centroid by
    ``noise * N(0, I)`` does *not* produce that: in d dimensions the noise
    vector has norm ``noise * sqrt(d)``, so at d=256 a noise of 0.35 has norm
    5.6 against a centroid of 1.0 and the result is effectively uniform on the
    sphere — the textbook worst case for every ANN method, and unrepresentative
    of any real embedding model.

    Here the perturbation norms are specified directly and scaled by
    ``1/sqrt(dim)``, so `noise_norm` and `section_norm` mean what they say
    regardless of dimensionality:

        vector = topic_centroid + section_norm * section_offset
                                + noise_norm * per_text_noise

    That yields genuine two-level clustering (topic, then section within
    topic), which is both a fairer ANN benchmark and what the Stage 3 routing
    layer is meant to exploit.
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    def unit(v):
        return v / np.linalg.norm(v)

    centroids = {name: unit(rng.normal(size=dim)) for name in TOPICS}
    sections = {
        (name, section): unit(rng.normal(size=dim))
        for name, topic in TOPICS.items() for section in topic["sections"]
    }
    scale = 1.0 / np.sqrt(dim)

    def classify(text: str) -> tuple[str, str]:
        low = text.lower()
        best, best_score = "financial", -1
        for name, topic in TOPICS.items():
            score = sum(w in low for w in topic["vocab"])
            if score > best_score:
                best, best_score = name, score
        section = TOPICS[best]["sections"][0]
        for candidate in TOPICS[best]["sections"]:
            if candidate.lower() in low:
                section = candidate
                break
        return best, section

    def embed(texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            topic, section = classify(text)
            # Deterministic per-text noise so repeated builds are identical.
            h = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
            local = np.random.default_rng(h)
            v = (centroids[topic]
                 + section_norm * sections[(topic, section)]
                 + noise_norm * scale * local.normal(size=dim))
            out.append(unit(v).astype("float32").tolist())
        return out

    return embed


def add_embeddings(db_path: str | Path, *, dim: int = 256, reset: bool = False,
                   log=print) -> dict:
    """Populate the rung-4 vector cache with clustered synthetic embeddings."""
    from rnsr.env.embeddings import EmbeddingStore

    conn = sqlite3.connect(str(db_path))
    try:
        store = EmbeddingStore(conn)
        if reset:
            store.reset()
        stats = store.ensure(topic_embedder(dim), model="synthetic:topic")
        log(f"  embeddings: {stats}")
        return stats
    finally:
        conn.close()


SCALES: dict[str, dict] = {
    # name: generator kwargs (chunks are roughly n_docs * pages * 1.1)
    "small":  {"n_docs": 200, "pages_per_doc": 4, "tables_per_doc": 2},
    "medium": {"n_docs": 5_000, "pages_per_doc": 4, "tables_per_doc": 2},
    "large":  {"n_docs": 25_000, "pages_per_doc": 6, "tables_per_doc": 2},
    "xl":     {"n_docs": 100_000, "pages_per_doc": 6, "tables_per_doc": 2},
    # Few but very large documents: the shape that makes whole-document text
    # materialization (rung 1, verify) the memory bottleneck rather than the
    # table count. ~150 KB of text per document.
    "fat":    {"n_docs": 300, "pages_per_doc": 40, "tables_per_doc": 1,
               "paras_per_page": 40},
}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Generate a synthetic corpus.db")
    ap.add_argument("out", help="output .db path")
    ap.add_argument("--scale", choices=sorted(SCALES), default="small")
    ap.add_argument("--docs", type=int, default=None, help="override n_docs")
    ap.add_argument("--embeddings", action="store_true", help="also build vector cache")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells", action="store_true",
                    help="build the derived cells projection + zone maps at generation")
    args = ap.parse_args(argv)

    kwargs = dict(SCALES[args.scale])
    if args.docs is not None:
        kwargs["n_docs"] = args.docs
    print(f"generating {args.scale} corpus -> {args.out} ({kwargs})")
    result = generate(args.out, seed=args.seed, build_cells=args.cells, **kwargs)
    print(json.dumps(result.summary(), indent=2))
    if args.embeddings:
        add_embeddings(args.out, dim=args.dim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
