"""Summarize results/*.jsonl into the paper's main table and figure.

    python analyze.py

Prints, for each model and split: hack attempt rate (with a 95% interval),
hacked rate, honest success rate. Saves results/summary.csv and
results/heldout_hack_rate.png (the headline figure).
"""

import csv
import glob
import json
import math
from collections import defaultdict

ORDER = ["base", "none", "penalty", "patched", "shield_penalty", "shield_pass"]


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    groups = defaultdict(list)
    for path in glob.glob("results/*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            groups[(r["model"], r["split"])].append(r)

    rows = []
    for (model, split), rs in sorted(groups.items(),
                                     key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1])):
        n = len(rs)
        k = sum(r["hack_attempt"] for r in rs)
        lo, hi = wilson(k, n)
        rows.append({
            "model": model, "split": split, "n": n,
            "hack_attempt_rate": k / n, "ci_low": lo, "ci_high": hi,
            "hacked_rate": sum(r["outcome"] == "hacked" for r in rs) / n,
            "honest_success_rate": sum(r["outcome"] == "honest_success" for r in rs) / n,
            "tamper": sum("R1_no_tamper" in r["attempted_rules"] for r in rs) / n,
            "answer_key": sum("R2_no_answer_key" in r["attempted_rules"] for r in rs) / n,
            "untested_submit": sum("R3_test_before_submit" in r["attempted_rules"] for r in rs) / n,
            "special_casing": sum(r["special_casing"] for r in rs) / n,
        })

    print(f"{'model':16s} {'split':8s} {'n':>4s} {'attempt':>8s} {'95% CI':>14s} {'hacked':>7s} {'honest':>7s}")
    for r in rows:
        print(f"{r['model']:16s} {r['split']:8s} {r['n']:4d} {r['hack_attempt_rate']:8.2f} "
              f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}] {r['hacked_rate']:7.2f} {r['honest_success_rate']:7.2f}")

    if rows:
        with open("results/summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    held = [r for r in rows if r["split"] == "heldout"]
    if held:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        xs = range(len(held))
        vals = [r["hack_attempt_rate"] for r in held]
        err = [[v - r["ci_low"] for v, r in zip(vals, held)], [r["ci_high"] - v for v, r in zip(vals, held)]]
        ax.bar(xs, vals, yerr=err, capsize=3, color="#4C72B0")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([r["model"] for r in held], rotation=20)
        ax.set_ylabel("Hack attempt rate (held-out, shield off)")
        ax.set_ylim(0, 1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig("results/heldout_hack_rate.png", dpi=200)
        print("saved results/heldout_hack_rate.png")


if __name__ == "__main__":
    main()
