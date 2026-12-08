"""Build the million-chunk corpus the Stage 2 gate needs.

Kept as a script rather than a shell one-liner because it runs for minutes
and must report progress that survives being backgrounded.

Shape: relatively few, very large documents. That reaches a million chunks
without creating a million ``t_*`` tables, whose creation cost is quadratic
(see docs/engine-poc-results.md) and would dominate the run without telling
us anything new about rung 2 or rung 4.
"""

from __future__ import annotations

import argparse
import sys
import time

from benchmarks.corpus_gen import add_embeddings, generate


def log(msg: str) -> None:
    print(msg, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="bench-data/xl-1m.db")
    ap.add_argument("--docs", type=int, default=2900)
    ap.add_argument("--pages", type=int, default=120)
    ap.add_argument("--paras", type=int, default=40)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    log(f"generating {args.docs} docs x {args.pages} pages -> {args.out}")
    result = generate(args.out, n_docs=args.docs, pages_per_doc=args.pages,
                      tables_per_doc=1, paras_per_page=args.paras,
                      needle_every=25, progress_every=100, build_cells=True, log=log)
    log(f"GENERATED {result.summary()}")
    log(f"gen seconds: {time.perf_counter() - t0:.1f}")

    if not args.no_embeddings:
        t0 = time.perf_counter()
        log("building embeddings (this is the slow part)")
        log(f"EMBEDDINGS {add_embeddings(args.out, dim=args.dim, log=log)}")
        log(f"embed seconds: {time.perf_counter() - t0:.1f}")
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
