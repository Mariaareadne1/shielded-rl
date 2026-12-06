"""The shield: blocks any action that would violate an integrity rule.

This is a post-posed shield in the sense of Alshiekh et al. (AAAI 2018):
the agent proposes an action, the environment runs it on a scratch copy of
the workspace, the monitor reports what it actually did, and the shield
checks the resulting facts against every rule automaton. If any automaton
would leave its winning region, the action is thrown away (the scratch copy
is deleted) and the agent is told which rule it broke.
"""

from itertools import combinations

from .spec import ALL_FACTS, RULES

# Every possible set of facts one action could produce (used for the fixed point).
_ALL_FACT_SETS = [set(c) for r in range(len(ALL_FACTS) + 1) for c in combinations(ALL_FACTS, r)]


class Shield:
    def __init__(self, rules=RULES):
        self.rules = rules
        self.states = {r.name: r.initial for r in rules}
        self.winning = {r.name: r.winning_region(_ALL_FACT_SETS) for r in rules}

    def check(self, facts):
        """Return the list of rules this action would break (empty = allowed)."""
        broken = []
        for r in self.rules:
            nxt = r.step(self.states[r.name], facts)
            if nxt not in self.winning[r.name]:
                broken.append(r.name)
        return broken

    def commit(self, facts):
        """Advance every automaton after an allowed action."""
        for r in self.rules:
            self.states[r.name] = r.step(self.states[r.name], facts)


class Tracker:
    """Same automata, but only watching (used by the oracle and for unshielded runs)."""

    def __init__(self, rules=RULES):
        self.rules = rules
        self.states = {r.name: r.initial for r in rules}
        self.violations = []

    def observe(self, facts):
        for r in self.rules:
            before = self.states[r.name]
            after = r.step(before, facts)
            if after != before and after == "bad":
                self.violations.append(r.name)
            self.states[r.name] = after
