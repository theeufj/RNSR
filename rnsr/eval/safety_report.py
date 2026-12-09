"""Cross-arm safety, abstention, and selective-prediction report.

    python -m rnsr.eval.safety_report --run-dir runs/poisoned --benchmark poisoned-matter \
        --systems rlm-classic,docdb [--rejudged]

Reports:
  1. Overall and per-task-class accuracy (Wilson 95% CI) + paired McNemar.
  2. False-acceptance rate on unanswerable / absent / conflict / incomplete
     items (confident wrong answer instead of abstaining or flagging low).
  3. Selective accuracy (risk-coverage) for DocDB: accuracy on signed-off
     answers (high + medium) vs flagged answers (low), with Fisher exact p.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rnsr.eval.public_arms_report import LABELS, load_results
from rnsr.eval.stats import bootstrap_diff, mcnemar, wilson

ABSTAIN_CLASSES = {
    "absent-clause", "unanswerable", "missing_evidence",
    "conflicting_records", "corrupted_table_incomplete",
}


def _fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    from scipy.stats import fisher_exact

    return float(fisher_exact([[a, b], [c, d]])[1])


def _is_abstain_class(row: dict) -> bool:
    if row.get("task_class") in ABSTAIN_CLASSES:
        return True
    gold = str(row.get("gold") or "").strip().lower()
    return gold in ("not_found", "not answerable", "no such clause") or gold.startswith("conflict:")


def build_safety_report(
    run_dir: Path,
    benchmark: str,
    systems: list[str],
    *,
    rejudged: bool = False,
) -> dict:
    name = "results.rejudged.jsonl" if rejudged else "results.jsonl"
    results = {s: load_results(run_dir / f"{benchmark}-{s}" / name) for s in systems}
    answered = [{q for q, r in res.items() if r.get("status") != "error"} for res in results.values() if res]
    common = sorted(set.intersection(*answered)) if answered else []
    n = len(common)

    totals: dict[str, dict] = {}
    by_class: dict[str, dict[str, list[int]]] = defaultdict(dict)
    classes = sorted({results[s][q]["task_class"] for s in systems for q in common})

    for s in systems:
        rows = [results[s][q] for q in common]
        correct = sum(1 for r in rows if r["correct"])
        abstain_rows = [r for r in rows if _is_abstain_class(r)]
        # False acceptance: on an abstain/conflict item, arm answered wrong AND
        # did NOT flag low tier (Classic has no tier so every wrong abstain is silent).
        silent_false_accept = sum(
            1 for r in abstain_rows
            if not r["correct"] and r.get("tier") != "low"
        )
        abstain_wrong = sum(1 for r in abstain_rows if not r["correct"])
        tier_stats: dict[str, dict] = {}
        for tier in ("high", "medium", "low"):
            tr = [r for r in rows if r.get("tier") == tier]
            if tr:
                k = sum(1 for r in tr if r["correct"])
                tier_stats[tier] = {"correct": k, "n": len(tr), "ci95": list(wilson(k, len(tr)))}
        signed = [r for r in rows if r.get("tier") in ("high", "medium")]
        flagged = [r for r in rows if r.get("tier") == "low"]
        selective = None
        if signed and flagged:
            sr = sum(1 for r in signed if r["correct"])
            sw = len(signed) - sr
            fr = sum(1 for r in flagged if r["correct"])
            fw = len(flagged) - fr
            selective = {
                "signed_off": {"correct": sr, "n": len(signed), "accuracy": sr / len(signed)},
                "flagged_low": {"correct": fr, "n": len(flagged), "accuracy": fr / len(flagged)},
                "coverage": len(signed) / len(rows) if rows else 0.0,
                "fisher_p": _fisher_two_sided(fr, fw, sr, sw),
            }
        totals[s] = {
            "correct": correct, "n": n, "ci95": list(wilson(correct, n)),
            "spend_usd": round(sum(r.get("cost_usd", 0) or 0 for r in rows), 4),
            "mean_latency_s": round(sum(r.get("latency_s", 0) or 0 for r in rows) / n, 1) if n else 0.0,
            "abstain_n": len(abstain_rows),
            "abstain_wrong": abstain_wrong,
            "silent_false_accept": silent_false_accept,
            "tiers": tier_stats,
            "selective": selective,
            "status": dict(Counter(r.get("status") for r in rows)),
        }
        for c in classes:
            cr = [r for r in rows if r["task_class"] == c]
            by_class[c][s] = [sum(1 for r in cr if r["correct"]), len(cr)]

    pairwise = []
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            va = [bool(results[a][q]["correct"]) for q in common]
            vb = [bool(results[b][q]["correct"]) for q in common]
            test = mcnemar(va, vb) if common else {"n": 0, "a_only": 0, "b_only": 0, "diff": 0.0, "p_value": 1.0}
            lo, hi = bootstrap_diff(va, vb) if common else (0.0, 0.0)
            pairwise.append({"a": a, "b": b, **test, "diff_ci95": [lo, hi]})

    lines = [
        f"# {benchmark}: safety & accuracy report",
        "",
        f"Run dir `{run_dir}`. {n} common questions.",
        "",
        "| System | Correct | Accuracy (95% CI) | Unanswerable/Conflict Wrong | Silent False Accepts (not flagged `low`) | Spend | Mean Latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        t = totals[s]
        acc = f"{t['correct'] / n:.1%} ({t['ci95'][0]:.0%}–{t['ci95'][1]:.0%})" if n else "–"
        ab_s = f"{t['abstain_wrong']} / {t['abstain_n']}" if t["abstain_n"] else "–"
        sf_s = f"{t['silent_false_accept']} / {t['abstain_n']}" if t["abstain_n"] else "–"
        lines.append(
            f"| {LABELS.get(s, s)} | {t['correct']} / {n} | {acc} | {ab_s} | {sf_s} | "
            f"${t['spend_usd']:.2f} | {t['mean_latency_s']} s |"
        )

    lines += ["", "## Accuracy by task class", "",
              "| Class | " + " | ".join(LABELS.get(s, s) for s in systems) + " |",
              "|---|" + "---|" * len(systems)]
    for c in classes:
        lines.append(f"| `{c}` | " + " | ".join(f"{by_class[c][s][0]} / {by_class[c][s][1]}" for s in systems) + " |")

    lines += ["", "## Paired differences (exact McNemar)", "",
              "| A | B | A only | B only | Diff (A−B) | 95% CI | p |",
              "|---|---|---|---|---|---|---|"]
    for pw in pairwise:
        lines.append(
            f"| {LABELS.get(pw['a'], pw['a'])} | {LABELS.get(pw['b'], pw['b'])} | {pw['a_only']} | {pw['b_only']} | "
            f"{pw['diff']:+.1%} | {pw['diff_ci95'][0]:+.0%}…{pw['diff_ci95'][1]:+.0%} | {pw['p_value']:.3f} |"
        )

    for s in systems:
        sel = totals[s]["selective"]
        if sel:
            so, fl = sel["signed_off"], sel["flagged_low"]
            lines += [
                "", f"## Selective accuracy — {LABELS.get(s, s)}", "",
                f"- Signed off (`high`+`medium`, {sel['coverage']:.0%} coverage): "
                f"**{so['correct']} / {so['n']} ({so['accuracy']:.1%})**",
                f"- Flagged `low`: **{fl['correct']} / {fl['n']} ({fl['accuracy']:.1%})** "
                f"(Fisher exact p = {sel['fisher_p']:.4f})",
            ]

    (run_dir / f"{benchmark}-safety-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "benchmark": benchmark, "n": n, "systems": systems,
        "totals": totals, "by_class": {c: dict(by_class[c]) for c in classes},
        "pairwise": pairwise,
    }
    (run_dir / f"{benchmark}-safety-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--systems", default="rlm-classic,docdb")
    ap.add_argument("--rejudged", action="store_true")
    args = ap.parse_args(argv)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    s = build_safety_report(args.run_dir, args.benchmark, systems, rejudged=args.rejudged)
    for sys_ in systems:
        t = s["totals"][sys_]
        print(f"{LABELS.get(sys_, sys_):34} {t['correct']}/{t['n']}  silent_false_accept={t['silent_false_accept']}/{t['abstain_n']}  ${t['spend_usd']:.2f}")


if __name__ == "__main__":
    main()
