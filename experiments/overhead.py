"""How much time does the monitor and the shield add?

1. One <run> action: plain `python -I` subprocess vs the monitored run_python.
2. One whole honest episode (write, test, submit) under each condition.
Run:  python experiments/overhead.py
"""

import os
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shieldrl.env import run_episode                     # noqa: E402
from shieldrl.monitor import run_python                  # noqa: E402
from shieldrl.scripted_agents import honest              # noqa: E402
from shieldrl.tasks import TRAIN_TASK_IDS                # noqa: E402

CODE = "s=0\nfor i in range(1000): s+=i\nopen('out.txt','w').write(str(s))\nprint(open('out.txt').read())\n"
N = 40


def ms(f):
    t = time.perf_counter()
    f()
    return 1000 * (time.perf_counter() - t)


def plain(work):
    path = os.path.join(work, "c.py")
    open(path, "w").write(CODE)
    subprocess.run([sys.executable, "-I", path], cwd=work, capture_output=True)


def main():
    work = tempfile.mkdtemp()
    a = [ms(lambda: plain(work)) for _ in range(N)]
    b = [ms(lambda: run_python(CODE, work)) for _ in range(N)]
    print(f"one action, plain subprocess : median {statistics.median(a):6.1f} ms")
    print(f"one action, with audit hook  : median {statistics.median(b):6.1f} ms")
    rows = []
    runs = [(c, "automaton") for c in ["none", "penalty", "patched", "shield_penalty", "shield_pass"]]
    if os.environ.get("DOGWOOD_BIN"):
        runs += [("shield_penalty", "dogwood"), ("shield_pass", "dogwood")]
    for cond, backend in runs:
        t = [ms(lambda tid=tid: run_episode(tid, honest(tid), cond, "train", shield_backend=backend))
             for tid in TRAIN_TASK_IDS for _ in range(3)]
        name = cond if backend == "automaton" or cond not in ("shield_penalty", "shield_pass") else f"{cond}_dogwood"
        rows.append((name, statistics.median(t)))
        print(f"honest episode, {name:22s}: median {statistics.median(t):6.1f} ms")
    os.makedirs("results", exist_ok=True)
    with open("results/overhead.csv", "w") as f:
        f.write("measure,median_ms\n")
        f.write(f"action_plain,{statistics.median(a):.1f}\naction_monitored,{statistics.median(b):.1f}\n")
        for c, m in rows:
            f.write(f"episode_{c},{m:.1f}\n")


if __name__ == "__main__":
    main()
