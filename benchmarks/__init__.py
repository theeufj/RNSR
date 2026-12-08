"""Benchmark harness for the staged corpus-storage upgrade.

Stage entry/exit criteria live here: every stage of docs/engine-poc-plan.md
is gated on numbers produced by ``benchmarks.bench``, measured on corpora
produced by ``benchmarks.corpus_gen``.
"""
