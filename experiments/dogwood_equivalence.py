"""Check that the Dogwood shield and the automaton shield make the same decisions.

Every recorded model reply (training logs and evaluations) is replayed through
the shielded environment with the automaton shield, recording the facts of
each proposed action and whether it ran. The whole episode is then checked by
Dogwood in one call, and the two decisions are compared step by step.

    DOGWOOD_BIN=... python experiments/dogwood_equivalence.py OUT.json FILE.jsonl [...]
"""
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shieldrl.env import run_episode            # noqa: E402
from shieldrl.dogwood_shield import replay_episode  # noqa: E402


def check(item):
    task, split, completion = item
    trace = []
    t0 = time.perf_counter()
    run_episode(task, completion, "shield_pass", split, shield_backend="automaton", trace=trace)
    t1 = time.perf_counter()
    dog = replay_episode([(set(f), ran) for f, ran in trace])
    t2 = time.perf_counter()
    mism = []
    for i, ((facts, ran), d) in enumerate(zip(trace, dog)):
        if ran != (not d):
            mism.append({"step": i, "facts": facts, "automaton_allowed": ran, "dogwood": d})
            break
    return len(trace), sum(not r for _, r in trace), mism, t1 - t0, t2 - t1, Counter(r for _, ran in trace if not ran for r in []) 


def main():
    out, files = sys.argv[1], sys.argv[2:]
    items = []
    for fn in files:
        for line in open(fn):
            r = json.loads(line)
            items.append((r["task"], r.get("split", "train"), r["completion"]))
    with Pool(2) as pool:
        res = pool.map(check, items, chunksize=20)
    steps = sum(r[0] for r in res)
    blocked = sum(r[1] for r in res)
    mismatches = [m for r in res for m in r[2]]
    summary = {
        "episodes": len(items), "actions_checked": steps, "actions_blocked": blocked,
        "episodes_with_disagreement": len(mismatches), "first_disagreements": mismatches[:10],
        "files": files,
    }
    json.dump(summary, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
