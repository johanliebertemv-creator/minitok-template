"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .automata import NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    """Parse the project dialect, with postfix repetition binding most tightly."""
    pos = 0
    def union():
        nonlocal pos
        nodes = [concat()]
        while pos < len(regex) and regex[pos] == "|":
            pos += 1
            nodes.append(concat())
        return nodes[0] if len(nodes) == 1 else _Node("union", children=nodes)
    def concat():
        nonlocal pos
        nodes = []
        while pos < len(regex) and regex[pos] not in ")|":
            node = atom()
            while pos < len(regex) and regex[pos] == "*":
                pos += 1
                node = _Node("plus", children=[node])
            nodes.append(node)
        if not nodes:
            raise RegexSyntaxError(f"expected expression at position {pos}")
        return nodes[0] if len(nodes) == 1 else _Node("concat", children=nodes)
    def atom():
        nonlocal pos
        c = regex[pos]
        pos += 1
        if c == "(":
            node = union()
            if pos >= len(regex) or regex[pos] != ")":
                raise RegexSyntaxError("unbalanced parentheses")
            pos += 1
            return node
        if c == "*":
            raise RegexSyntaxError("unexpected repetition operator")
        if c == "\\":
            if pos == len(regex):
                raise RegexSyntaxError("dangling escape")
            c = regex[pos]
            pos += 1
            return _Node("literal", c)
        if c == "<":
            end = regex.find(">", pos)
            name = regex[pos:end] if end >= 0 else ""
            if name and name.isascii() and name.isalpha():
                if name not in ("letter", "digit"):
                    raise RegexSyntaxError(f"unknown shorthand class: {name}")
                pos = end + 1
                return _Node("class", name)
        return _Node("literal", c)
    node = union()
    if pos != len(regex):
        raise RegexSyntaxError(f"unexpected character at position {pos}")
    return node


def compile_regex(regex: str) -> NFA:
    """Construct one Thompson fragment for each node of the parsed expression."""
    from string import ascii_letters, digits
    from .automata import EPS
    tree = parse(regex)
    nfa = NFA()
    def state():
        q = len(nfa.states)
        nfa.states.add(q)
        return q
    def edge(a, symbol, b):
        nfa.transitions.setdefault(a, {}).setdefault(symbol, set()).add(b)
        if symbol != EPS:
            nfa.alphabet.add(symbol)
    def build(node):
        a, b = state(), state()
        if node.kind in ("literal", "class"):
            chars = node.value if node.kind == "literal" else (ascii_letters if node.value == "letter" else digits)
            for ch in chars:
                edge(a, ch, b)
        elif node.kind == "union":
            for child in node.children:
                x, y = build(child)
                edge(a, EPS, x)
                edge(y, EPS, b)
        elif node.kind == "concat":
            previous = a
            for child in node.children:
                x, y = build(child)
                edge(previous, EPS, x)
                previous = y
            edge(previous, EPS, b)
        elif node.kind == "plus":
            x, y = build(node.children[0])
            edge(a, EPS, x)
            edge(y, EPS, x)
            edge(y, EPS, b)
        return a, b
    nfa.start, end = build(tree)
    nfa.accepts = {end}
    return nfa
