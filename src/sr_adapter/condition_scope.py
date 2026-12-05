"""Match a proposed Boolean tree to an explicitly delimited source condition."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace


_OPEN = {"(": ")", "（": "）"}
_AND = r"かつ|および|及び|並びに|ならびに|\band\b|∧|&&"
_OR = r"または|又は|もしくは|若しくは|あるいは|\bor\b|∨|\|\|"
_PREFIX_NOT = r"\bnot\b|¬"
_POSTFIX_NOT = r"が成立しない|が成立しません|を満たさない|を満たしません|ではない|ではありません|でない"
EXPLICIT_AND = re.compile(_AND, re.I)
EXPLICIT_OR = re.compile(_OR, re.I)
EXPLICIT_NEGATION = re.compile(rf"{_PREFIX_NOT}|{_POSTFIX_NOT}", re.I)
_TOKEN = re.compile(
    rf"(?P<space>\s+)|(?P<open>[(（])|(?P<close>[)）])|(?P<and>{_AND})|(?P<or>{_OR})"
    rf"|(?P<prefix>{_PREFIX_NOT})|(?P<suffix>{_POSTFIX_NOT})",
    re.I,
)
_NON_ATOMIC = re.compile(
    rf"[()（）「」、，,；;。∧∨⊕⇒⇔!&|]|{_AND}|{_OR}|{_PREFIX_NOT}|{_POSTFIX_NOT}"
    r"|いずれか|両方|双方|を除く|以外|ない|なし|無し|無い|ません|不成立|非(?:該当|適用)"
    r"|\b(?:both|either|neither|nor|xor|iff|without)\b",
    re.I,
)
_MAX_NESTING = 32


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class _Node:
    operator: str
    start: int
    end: int
    children: tuple[_Node, ...] = ()
    fact: str | None = None
    unbounded_negation: bool = False


def _tokenize(text: str, facts: dict[str, tuple[int, int]]) -> list[_Token]:
    intervals = sorted((start, end, name) for name, (start, end) in facts.items())
    tokens = []
    position = 0
    for start, end, name in [*intervals, (len(text), len(text), None)]:
        if name is not None:
            if not position <= start < end <= len(text):
                raise ValueError("Explicit condition facts require distinct, non-overlapping source spans")
            exact = text[start:end]
            if exact.strip() != exact or _NON_ATOMIC.search(exact):
                raise ValueError("A condition fact cannot absorb a connective, delimiter or negation")
        while position < start:
            token = _TOKEN.match(text, position)
            if token is None or token.end() > start:
                raise ValueError("Explicit condition contains text outside its quoted operands and operators")
            if token.lastgroup != "space":
                tokens.append(_Token(token.lastgroup, token[0], position, token.end()))
            position = token.end()
        if name is not None:
            tokens.append(_Token("fact", name, start, end))
            position = end
    tokens.append(_Token("end", "", len(text), len(text)))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]):
        self.tokens = tokens
        self.position = 0

    def _peek(self):
        return self.tokens[self.position]

    def _take(self):
        token = self._peek()
        self.position += 1
        return token

    def parse(self) -> _Node:
        result = self._level(depth=0)
        if self._peek().kind != "end":
            raise ValueError("Unexpected delimiter or operator in explicit condition")
        return result

    def _level(self, *, depth: int) -> _Node:
        operands = [self._operand(depth=depth)]
        operators = set()
        while self._peek().kind in ("and", "or"):
            operators.add(self._take().kind)
            operands.append(self._operand(depth=depth))
        if not operators:
            return operands[0]
        if len(operators) != 1:
            raise ValueError("Mixed AND and OR need explicit parentheses at this condition level")
        if any(operand.unbounded_negation for operand in operands):
            raise ValueError("Negation alongside a connective needs explicit parentheses")
        operator, = operators
        return _Node(operator, operands[0].start, operands[-1].end, tuple(operands))

    def _operand(self, *, depth: int) -> _Node:
        prefix = self._take() if self._peek().kind == "prefix" else None
        atom = self._take()
        if atom.kind == "open":
            if depth >= _MAX_NESTING:
                raise ValueError("Explicit condition parentheses are nested too deeply")
            node = self._level(depth=depth + 1)
            closing = self._peek()
            if closing.kind != "close" or closing.value != _OPEN[atom.value]:
                raise ValueError("Unmatched parentheses in explicit condition")
            self._take()
            node = replace(node, start=atom.start, end=closing.end, unbounded_negation=False)
        elif atom.kind == "fact":
            node = _Node("fact", atom.start, atom.end, fact=atom.value)
        else:
            raise ValueError("Explicit condition operator is missing a quoted operand")
        suffix = self._take() if self._peek().kind == "suffix" else None
        if prefix is not None and suffix is not None:
            raise ValueError("Overlapping negations need explicit parentheses")
        if prefix is None and suffix is None:
            return node
        return _Node("not", prefix.start if prefix else node.start, suffix.end if suffix else node.end, (node,),
                     unbounded_negation=atom.kind != "open")


def verify_explicit_scope(
    text: str, facts: dict[str, tuple[int, int]], formulas: dict[str, tuple[str, list[str]]], root: str,
) -> dict[str, tuple[int, int]]:
    """Return the source intervals of a proposal with the same explicit tree.

    At a single parenthesis level a connective may repeat to form one n-ary
    operator. Explicit parentheses preserve nested operators even when the
    outer and inner connective are the same. Intervals are half-open offsets
    into the original expression, including the delimiters of operator nodes.
    """
    if not facts or facts.keys() & formulas.keys():
        raise ValueError("Explicit condition requires separately named facts and formulas")
    source = _Parser(_tokenize(text, facts)).parse()
    scopes = {}

    def match(node: _Node, identity: str):
        if identity in scopes:
            raise ValueError("Explicit condition formula cannot reuse an operand")
        if node.operator == "fact":
            if identity != node.fact:
                raise ValueError("Proposed operands do not match the condition's source order and scope")
            scopes[identity] = facts[identity]
            return
        operator, operands = formulas.get(identity, (None, ()))
        if operator != node.operator or len(operands) != len(node.children):
            raise ValueError("Proposed operators do not match the condition's source grouping or negation")
        scopes[identity] = node.start, node.end
        for child, operand in zip(node.children, operands, strict=True):
            match(child, operand)

    match(source, root)
    if scopes.keys() != facts.keys() | formulas.keys():
        raise ValueError("Explicit condition formula has unused operands")
    return scopes
