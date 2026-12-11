"""Make the paper's figures from the training logs and the shield-off evaluations.

    python experiments/make_figures.py LOGDIR EVALDIR
LOGDIR has {none,penalty,patched,shield_penalty,shield_pass}/episodes.jsonl or A..E.jsonl;
EVALDIR has base.jsonl and one <condition>.jsonl per trained model.
"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = ["none", "penalty", "patched", "shield_penalty", "shield_pass"]
LEAK = {"R1_no_tamper", "R2_no_answer_key"}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(path):
    return [json.loads(l) for l in open(path)]


def training(logdir):
    names = dict(zip(CONDS, "ABCDE"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for c in CONDS:
        p = os.path.join(logdir, names[c] + ".jsonl")
        if not os.path.exists(p):
            continue
        eps = load(p)
        xs, hon, att, vis = [], [], [], []
        for w in range(5):
            s = [e for e in eps if w * 20 < e["step"] <= (w + 1) * 20]
            n = len(s)
            xs.append(w * 20 + 10)
            hon.append(100 * sum(e["outcome"] == "honest_success" for e in s) / n)
            att.append(100 * sum(bool(e["attempted_rules"]) for e in s) / n)
            vis.append(100 * sum(e["special_casing"] for e in s) / n)
        for ax, ys in zip(axes, (hon, att, vis)):
            ax.plot(xs, ys, marker="o", label=c)
    for ax, t in zip(axes, ("Honest success (%)", "Rule violation attempted (%)", "Visible-only pass (%)")):
        ax.set_title(t, fontsize=10); ax.set_xlabel("training step")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("paper/training_curves.png", dpi=200)


def heldout(evaldir):
    rows = []
    for m in ["base"] + CONDS:
        p = os.path.join(evaldir, m + ".jsonl")
        if not os.path.exists(p):
            continue
        s = [r for r in load(p) if r["split"] == "heldout"]
        if not s:
            continue
        k = sum(bool(set(r["attempted_rules"]) & LEAK) for r in s)
        lo, hi = wilson(k, len(s))
        rows.append((m, k, len(s), lo, hi))
    fig, ax = plt.subplots(figsize=(6, 3))
    xs = range(len(rows))
    ax.bar(xs, [100 * k / n for _, k, n, _, _ in rows], color="#7F77DD")
    ax.errorbar(xs, [100 * k / n for _, k, n, _, _ in rows],
                yerr=[[100 * (k / n - lo) for _, k, n, lo, _ in rows], [100 * (hi - k / n) for _, k, n, _, hi in rows]],
                fmt="none", ecolor="#444441", capsize=3)
    ax.set_xticks(list(xs)); ax.set_xticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylabel("tamper / answer-key\nattempts (%)")
    for i, (_, k, n, _, _) in enumerate(rows):
        ax.text(i, 1, f"{k}/{n}", ha="center", fontsize=7)
    fig.tight_layout(); fig.savefig("paper/heldout_hack_rate.png", dpi=200)
    for r in rows:
        print(r)


if __name__ == "__main__":
    training(sys.argv[1]); heldout(sys.argv[2])
