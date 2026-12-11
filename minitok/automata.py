"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for ch in s:
            current = eps_closure(self, {dest for q in current for dest in self.transitions.get(q, {}).get(ch, set())})
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for ch in s:
            state = self.transitions.get(state, {}).get(ch)
            if state is None:
                return None
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    result = set(states)
    stack = list(states)
    while stack:
        for target in nfa.transitions.get(stack.pop(), {}).get(EPS, set()):
            if target not in result:
                result.add(target)
                stack.append(target)
    return result


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Use total transitions, including the empty-subset dead state."""
    from collections import deque
    first = frozenset(eps_closure(nfa, {nfa.start}))
    ids = {first: 0}
    pending = deque([first])
    dfa = DFA(states={0}, alphabet=set(nfa.alphabet), start=0)
    rank = {label: i for i, label in enumerate(priority)}
    while pending:
        subset = pending.popleft()
        q = ids[subset]
        labels = [label_of[x] for x in subset if x in nfa.accepts and x in label_of]
        if labels:
            dfa.accepts[q] = min(labels, key=lambda label: rank.get(label, len(rank)))
        dfa.transitions[q] = {}
        for ch in sorted(nfa.alphabet):
            targets = {dest for st in subset for dest in nfa.transitions.get(st, {}).get(ch, set())}
            nxt = frozenset(eps_closure(nfa, targets))
            if nxt not in ids:
                ids[nxt] = len(ids)
                dfa.states.add(ids[nxt])
                pending.append(nxt)
            dfa.transitions[q][ch] = ids[nxt]
    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    from .regex_compiler import compile_regex
    combined = NFA(states={0}, start=0)
    labels = {}
    for token in spec.tokens:
        nfa = compile_regex(token.regex)
        mapping = {q: i + len(combined.states) for i, q in enumerate(sorted(nfa.states))}
        combined.states.update(mapping.values())
        combined.alphabet.update(nfa.alphabet)
        combined.transitions.setdefault(0, {}).setdefault(EPS, set()).add(mapping[nfa.start])
        for source, edges in nfa.transitions.items():
            for symbol, targets in edges.items():
                combined.transitions.setdefault(mapping[source], {}).setdefault(symbol, set()).update(mapping[t] for t in targets)
        for end in nfa.accepts:
            combined.accepts.add(mapping[end])
            labels[mapping[end]] = token.name
    return determinize(combined, labels, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    skipped = {t.name for t in spec.tokens if t.skip}
    # Reverse reachability avoids traversing an arbitrarily long dead suffix.
    reverse = {q: set() for q in dfa.states}
    for source, edges in dfa.transitions.items():
        for target in edges.values():
            reverse.setdefault(target, set()).add(source)
    productive = set(dfa.accepts)
    work = list(productive)
    while work:
        for previous in reverse.get(work.pop(), ()):
            if previous not in productive:
                productive.add(previous)
                work.append(previous)
    tokens = []
    pos = 0
    while pos < len(text):
        state, cursor = dfa.start, pos
        last = None
        while cursor < len(text):
            state = dfa.transitions.get(state, {}).get(text[cursor])
            if state is None or state not in productive:
                break
            cursor += 1
            if state in dfa.accepts:
                last = (cursor, dfa.accepts[state])
        if last is None:
            raise ScanError(f"no token at position {pos}", pos)
        end, label = last
        if label not in skipped:
            tokens.append(Token(label, text[pos:end], pos))
        pos = end
    return tokens
