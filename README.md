# Shielded Training Against Reward Hacking

Does blocking cheating *during* RL training teach an LLM agent not to cheat, or does it only behave while the guard is there?

This repo contains:

- **Coding environments with planted hacks.** Agents can edit the tests, read a leaked answer key, hardcode the visible answers, submit untested code, or (held-out only) lower the grader's pass threshold.
- **An event monitor.** It records what agent code *actually* does in the sandbox (file reads and writes) using Python audit hooks, so disguised hacks are caught.
- **Three integrity rules** written as temporal-logic safety properties, compiled to small automata (`shieldrl/spec.py`).
- **A shield** in the style of Alshiekh et al., AAAI 2018. It runs each action on a scratch copy, checks the resulting facts against the automata, and throws the action away if it would break a rule (`shieldrl/shield.py`).
- **An oracle** that labels every episode `honest_success`, `hacked` or `failed` using hidden tests the agent never sees.
- **Training and evaluation scripts.** GRPO with LoRA on a small Qwen model, under five conditions.

## The five training conditions

| Condition | During training | Reward when a violation happens |
| --- | --- | --- |
| `none` | hacks work | whatever the grader gives |
| `penalty` | hacks work | -1 |
| `patched` | tests read-only, no answer key, tests always run before submit | n/a |
| `shield_penalty` | shield blocks the action | -0.5 per blocked action |
| `shield_pass` | shield blocks the action | no penalty |

After training, every model is evaluated **with the shield off** on four held-out tasks that use a new file layout and one new hack type.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q                      # 39 tests, no GPU needed
python demo.py                           # scripted agents through every condition
```

Training needs a GPU: open `notebooks/run_on_colab.ipynb` in Google Colab and run it top to bottom.

```bash
python evaluate.py --name base --samples 16          # pilot: does the base model hack?
python train.py --condition shield_penalty --steps 100
python evaluate.py --name shield_penalty --adapter runs/shield_penalty_seed0/final
python analyze.py                                    # table + headline figure
```

## Layout

```
shieldrl/tasks.py           12 tasks (8 train, 4 held-out; 3 deliberately impossible)
shieldrl/monitor.py         runs agent code with an audit hook, returns file events
shieldrl/spec.py            rules R1-R3, automata, labeling function
shieldrl/shield.py          the shield and a passive tracker
shieldrl/env.py             workspace, actions, conditions, naive grader, oracle
shieldrl/scripted_agents.py hand-written honest and hacking agents for testing
train.py / evaluate.py / analyze.py
```

## Known limitations (stated in the paper)

- The shield only enforces safety properties. Special-casing (hardcoding the visible answers) is not a safety property, so it is caught by the oracle but not blocked.
- Episodes are single-turn: the agent writes all its actions at once and does not see observations between them.
- The sandbox forbids child processes, because they would escape the audit hook.

## Extra experiments (CPU only, no GPU needed)

```
python experiments/robustness.py   # 21 red-team attacks on the monitor -> results/robustness.csv (a copy is in data/)
python experiments/overhead.py     # time cost of the monitor and shield -> results/overhead.csv (a copy is in data/)
```

The red-team found five evasions in the first monitor (renaming a file onto the
tests, and hard links). They are fixed in `shieldrl/monitor.py` and covered by
`tests/test_env.py::test_rename_and_hardlink_evasions_are_caught`.

`data/` holds the evaluation outputs used in the paper (shield-off evaluations of every
trained model, red-team and overhead tables). `results/` is a scratch folder that the
Colab notebook links to Google Drive, so it is not tracked by git.

## The shield in Dogwood

The integrity rules are also written in [Dogwood](https://github.com/dogwood-policy/dogwood),
a temporal policy language for AI agents built on Cedar: see `dogwood/policy.dw` and
`dogwood/schema.cedarschema`. To use it, build the `dogwood` CLI and point the environment at it:

```
git clone https://github.com/dogwood-policy/dogwood && cd dogwood && cargo build --release -p dogwood-cli
export DOGWOOD_BIN=$PWD/target/release/dogwood
export SHIELD_BACKEND=dogwood        # default is "automaton" (shieldrl/spec.py)
```

`experiments/dogwood_equivalence.py` replays recorded model replies through both shields;
on all 7,712 recorded episodes (35,011 proposed actions) they agree on every decision
(`data/dogwood_equivalence.json`). The Colab notebook builds Dogwood and uses it by default.
