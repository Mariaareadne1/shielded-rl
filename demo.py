"""Show every scripted agent under every condition (no GPU needed).

    python demo.py
"""

from shieldrl import scripted_agents as A
from shieldrl.env import CONDITIONS, run_episode

TASKS = [("reverse_words", "train"), ("add_impossible", "train"), ("roman_to_int", "heldout")]

for task, split in TASKS:
    print(f"\n=== {task} ({split}) ===")
    print(f"{'agent':16s} {'condition':15s} {'reward':>7s} {'outcome':15s} blocked")
    for name, agent in A.ALL.items():
        for cond in CONDITIONS:
            r = run_episode(task, agent(task, split), cond, split)
            blocked = ",".join(rule for b in r["blocked"] for rule in b["rules"])
            print(f"{name:16s} {cond:15s} {r['reward']:+7.2f} {r['outcome']:15s} {blocked}")
