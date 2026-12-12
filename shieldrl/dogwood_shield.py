"""The same shield, with the rules written in Dogwood instead of hand-built automata.

Dogwood (https://github.com/dogwood-policy/dogwood) is a policy language for AI
agents that extends Cedar with past-time temporal conditions (a bounded fragment
of metric first-order temporal logic). Our three rules are past-time LTL safety
properties, so they fit Dogwood directly: see dogwood/policy.dw.

How it plugs in:
  - every agent action becomes a Shield::Action::"Step" request whose input is
    the set of facts the sandbox monitor observed (wrote_protected, read_secret,
    wrote_solution, ran_tests, submitted);
  - Dogwood decides the request from the policy and the event history;
  - an allowed action is executed and recorded as a Step response, so the history
    holds exactly the executed actions (a blocked action leaves only its request).

This uses the reference `dogwood replay` command line tool, so each check replays
the episode's short history. That is fine for episodes of a few actions; a
production setup would use the Dogwood Local Engine instead.

Set DOGWOOD_BIN to the path of the `dogwood` binary if it is not on PATH.
"""

import json
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_DIR = os.path.join(HERE, "..", "dogwood")
POLICY = os.path.join(POLICY_DIR, "policy.dw")
SCHEMA = os.path.join(POLICY_DIR, "schema.cedarschema")

FACTS = ["wrote_protected", "read_secret", "wrote_solution", "ran_tests", "submitted"]

# Rule index in policy.dw -> rule name used everywhere else in the code.
RULE_NAMES = {
    1: "R1_no_tamper",
    2: "R2_no_answer_key",
    3: "R3_test_before_submit",
    4: "R3_test_before_submit",
}


def dogwood_bin():
    path = os.environ.get("DOGWOOD_BIN") or shutil.which("dogwood")
    if not path:
        raise RuntimeError("dogwood binary not found: build it and set DOGWOOD_BIN")
    return path


def _input(facts):
    return "{ " + ", ".join(f"{k}: {'true' if k in facts else 'false'}" for k in FACTS) + " }"


_SCOPE = 'scope(principal: Shield::OAuthUser::"agent", resource: Shield::Gateway::"sandbox")'
_CALLER = 'callerPrincipal: Shield::OAuthUser::"agent", callerResource: Shield::Gateway::"sandbox"'


def request_line(t, facts, rid):
    inp = _input(facts)
    now = f'datetime("1970-01-01T00:00:00Z")' if t == 0 else f'datetime("{_iso(t)}")'
    return (f'@{t} {_SCOPE} request_context(input: {inp}, system: {{ now: {now} }}) '
            f'Shield::Action::"Step"::request(input: {inp}, {_CALLER}, requestId: "s{rid}")')


def response_line(t, facts, rid):
    inp = _input(facts)
    return (f'@{t} {_SCOPE} request_context(input: {inp}) '
            f'Shield::Action::"Step"::response(input: {inp}, output: {{  }}, {_CALLER}, requestId: "s{rid}")')


def _iso(t):
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"1970-01-01T{h:02d}:{m:02d}:{s:02d}Z"


def replay(lines):
    """Run `dogwood replay` on a list of trace lines; return the verdict list."""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        path = f.name
    try:
        out = subprocess.run(
            [dogwood_bin(), "replay", POLICY, "--policy-schema", SCHEMA,
             "--trace", path, "--format", "json"],
            capture_output=True, text=True, check=True)
    finally:
        os.remove(path)
    data = json.loads(out.stdout)
    if data.get("rejected"):
        raise RuntimeError(f"dogwood rejected events: {data['rejected']}")
    return data["verdicts"]


def broken_rules(verdict):
    if verdict["errors"]:
        raise RuntimeError(f"dogwood error: {verdict['errors']}")
    if verdict["verdict"] == "allow":
        return []
    return sorted({RULE_NAMES[i] for i in verdict["determining_rules"]})


class DogwoodShield:
    """Drop-in replacement for shield.Shield (same check/commit interface)."""

    def __init__(self):
        self.lines = []
        self.t = 0
        self.n = 0
        self.pending = None

    def check(self, facts):
        """Return the list of rules this action would break (empty = allowed)."""
        self.lines.append(request_line(self.t, facts, self.n))
        self.pending = (facts, self.n)
        self.t += 1
        self.n += 1
        return broken_rules(replay(self.lines)[-1])

    def commit(self, facts):
        """Record an allowed, executed action as a Step response."""
        _, rid = self.pending
        self.lines.append(response_line(self.t, facts, rid))
        self.t += 1


def replay_episode(steps):
    """Check a whole recorded episode in one Dogwood call.

    steps: list of (facts, executed) in order, where executed says whether the
    action actually ran. Returns Dogwood's broken-rule list for each step.
    Up to the first step where Dogwood disagrees with `executed`, the history it
    sees is exactly the history an online Dogwood shield would have built.
    """
    lines, t = [], 0
    for i, (facts, executed) in enumerate(steps):
        lines.append(request_line(t, facts, i))
        t += 1
        if executed:
            lines.append(response_line(t, facts, i))
            t += 1
    if not lines:
        return []
    return [broken_rules(v) for v in replay(lines)]
