"""Compile quoted guards and evaluate their Boolean expressions over supplied facts."""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Annotated, Literal

from pydantic import Field

from .relation_semantics import Name, Term, XSD, _Model, resolve_text_selector


LOGIC_VERSION = 12
NS = "urn:sr:grounded-rule:"
FACT, GUARD = NS + "fact", NS + "guard"
REQUIRES, EXCLUDES = NS + "requires", NS + "excludes"
QUOTE, LABEL, FORMULA = NS + "quote", NS + "label", NS + "formula"
_ALTERNATIVE = re.compile(r"または|又は|もしくは|若しくは|あるいは|いずれか|\bor\b", re.I)
_ALTERNATIVE_SEPARATOR = re.compile(r"または|又は|もしくは|若しくは|あるいは|\bor\b", re.I)
_CONJUNCTION = re.compile(r"両方|双方|かつ|および|及び|\bboth\b|\band\b", re.I)
_CONJUNCTION_SEPARATOR = re.compile(r"かつ|および|及び|\band\b", re.I)
_CONNECTIVES = ((_ALTERNATIVE, "or"), (_CONJUNCTION, "and"))
_LIMIT = re.compile(r"に限(?:ります|る|り)|のみ")
_EXCLUSION = re.compile(
    r"ただし[、，]?[^。！？]{1,300}?(?P<prefaced>対象外|適用外|除外|を除く)"
    r"|(?P<bare>(?:対象外|適用外)(?=(?:とする|とします|とし|となる|になる|である|です|だ)?\s*(?:[。．.！？!?、，]|$))"
    r"|除外(?=(?:する|します|される|されます)\s*(?:[。．.！？!?、，]|$))"
    r"|を除く(?=(?:ものとする)?\s*(?:[。．.！？!?、，]|$)))"
)
_CLAUSE_BOUNDARY = re.compile(r"[。．.！？!?、，；;]")
_CONDITIONAL_TARGET = re.compile(r"場合|とき|を(?:得|受け)て|条件と|前提と")
_SINGLE_SUFFIX = re.compile(r"(?:に限(?:る|り|ります)|は対象外(?:とする)?|は適用外(?:とする)?|は除外する|を除く)[。.]?$")
Alias = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")]


class FactProposal(_Model):
    id: Alias
    label: Name
    exact: Annotated[str, Field(min_length=1, max_length=2048)]
    occurrence: Annotated[int, Field(ge=0, le=10000)]


class FormulaProposal(_Model):
    id: Alias
    operator: Literal["and", "or", "not"]
    operands: list[Alias] = Field(min_length=1, max_length=24)


class GuardProposal(_Model):
    qualifier_index: Annotated[int, Field(ge=0, le=31)]
    facts: list[FactProposal] = Field(min_length=1, max_length=24)
    formulas: list[FormulaProposal] = Field(max_length=24)
    root: Alias


def logic_terms():
    kinds = [(FACT, "relation"), (GUARD, "relation")]
    kinds.extend((iri, "role") for iri in (REQUIRES, EXCLUDES, QUOTE, LABEL, FORMULA))
    return [Term(iri=iri, kind=kind, label=iri.removeprefix(NS)) for iri, kind in kinds]


def _atom(id, package, predicate, arguments):
    return {"id": id, "package_id": package, "operator": "atom", "predicate": predicate, "arguments": arguments}


def _operation(id, package, operator, operands):
    return {"id": id, "package_id": package, "operator": operator, "operands": operands}


def _ref(role, id):
    return {"role": role, "value": {"kind": "expression", "expression_id": id}}


def _source(role, value):
    return {"role": role, "value": value}


def _verify_partition(quote, operators, spans):
    text = quote["exact"]
    start = quote["start"]
    spans = sorted((left - start, right - start) for left, right in spans)
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Compound guard inputs must have separate, non-overlapping source spans")
    alternative = _ALTERNATIVE.search(text)
    conjunction = _CONJUNCTION.search(text)
    if "not" in operators or (alternative and conjunction):
        raise ValueError("Negation and mixed connectives within a guard require review")
    if alternative:
        if operators != {"or"}:
            raise ValueError("An explicit alternative requires only OR within its guard")
        _verify_operands(text, spans, _ALTERNATIVE_SEPARATOR, "alternative")
    elif "or" in operators or (conjunction and "and" not in operators):
        raise ValueError("The formula must preserve the guard's stated conjunction or alternative")
    elif "and" in operators:
        _verify_operands(text, spans, _CONJUNCTION_SEPARATOR, "conjunct")
    if len(spans) == 1:
        start, end = spans[0]
        core = _SINGLE_SUFFIX.sub("", text.removeprefix("ただし、")).strip(" 。.\n")
        if core not in text[start:end]:
            raise ValueError("One fact cannot represent only a fragment of a guard")


def _verify_operands(text, spans, connectors, label):
    left = 0
    for separator in connectors.finditer(text):
        if not any(left <= first < last <= separator.start() for first, last in spans):
            raise ValueError(f"A {label} before a connective is missing")
        left = separator.end()
    if not any(left <= first < last for first, last in spans):
        raise ValueError(f"A {label} after a connective is missing")


def _verify_scope(span, target, connectives, guards, *, operative_exclusion, lead=False):
    text, offset = span["exact"], span["start"]
    restriction_clauses = []
    for pattern, kind, reason in (
        (_LIMIT, "condition", "An explicit scope limit is missing from the formula"),
        (_EXCLUSION, "exception", "An explicit item or provision exclusion is missing from the formula"),
    ):
        for cue in pattern.finditer(text):
            left, right = cue.span(cue.lastgroup or 0)
            start, end = offset + left, offset + right
            if any(first <= start < end <= last for first, last in guards[kind]):
                clause = max((m.end() for m in _CLAUSE_BOUNDARY.finditer(text, 0, left)), default=0)
                restriction_clauses.append((offset + clause, end))
                continue
            # An exclusion predicate can be the operative prohibition itself.
            # Do not waive separately introduced or concatenated exceptions.
            if operative_exclusion and cue.lastgroup == "bare" and target["start"] <= start < end <= target["end"]:
                continue
            raise ValueError(reason)

    restriction_spans = guards["condition"] + guards["exception"] + restriction_clauses
    # A lead can name multiple actions. Keep the stricter connective check for
    # terminal and standalone provisions, where the target may swallow a guard.
    action_only = lead and not (_CLAUSE_BOUNDARY.search(target["exact"]) or _CONDITIONAL_TARGET.search(target["exact"]))
    for pattern, operator in _CONNECTIVES:
        for cue in pattern.finditer(text):
            start, end = offset + cue.start(), offset + cue.end()
            if (start, end, operator) in connectives:
                continue
            if (action_only and target["start"] <= start < end <= target["end"]
                    and not any(left < end and start < right for left, right in restriction_spans)):
                continue
            raise ValueError("An explicit connective in the item is missing from the formula")


def compile_logic(rule, *, id, package, source_id, record, by_id, chain, arguments):
    """Bind all atomic inputs within their typed qualifiers on one accepted branch."""
    guards = {item.qualifier_index: item for item in rule.logic}
    expected = {i for i, q in enumerate(rule.qualifiers) if q.kind in ("condition", "exception")}
    if not expected or len(guards) != len(rule.logic) or guards.keys() != expected:
        raise ValueError("Logic requires exactly one guard per condition or exception")
    if chain and not set(chain[1:-1]).issubset({q.passage for q in rule.qualifiers if q.kind == "condition"}):
        raise ValueError("Logic omits an intermediate scope")
    expressions, references = [], []
    groups = {"condition": [], "exception": []}
    spans_by_kind = {"condition": [], "exception": []}
    recognized_connectives = set()
    reading = record["text"]
    offset = 1 + len(rule.subjects) + len(rule.details)
    for i, guard in sorted(guards.items()):
        qualifier = rule.qualifiers[i]
        quoted = arguments[offset + i]["value"]
        quote = resolve_text_selector(reading, quoted["selector"])
        spans_by_kind[qualifier.kind].append((quote["start"], quote["end"]))
        identifier = f"{id}-q{i + 1}"
        ids, ancestry, seen_spans = {}, {}, set()
        for fact in guard.facts:
            span = resolve_text_selector(quote["exact"], {"kind": "text", "exact": fact.exact, "occurrence": fact.occurrence})
            left, right = quote["start"] + span["start"], quote["start"] + span["end"]
            if fact.id in ids or (left, right) in seen_spans or not fact.label.strip() or not fact.exact.strip():
                raise ValueError("Logic facts must have distinct IDs and source spans")
            seen_spans.add((left, right))
            fact_id = ids[fact.id] = f"{identifier}-fact-{fact.id}"
            ancestry[fact.id] = set()
            passage = by_id[qualifier.passage]
            selector = passage.select_span(reading, left - passage.start, right - passage.start)
            label = {"role": LABEL, "value": {"kind": "literal", "lexical": fact.label,
                                            "datatype": XSD + "string", "language": None}}
            anchor = _source(QUOTE, {"kind": "source", "node_id": source_id, "selector": selector})
            expressions.append(_atom(fact_id, package, FACT, [label, anchor]))
        operators = set()
        for group in guard.formulas:
            operands = group.operands
            if (group.id in ids or len(operands) != len(set(operands)) or not set(operands) <= ids.keys()
                    or (len(operands) != 1 if group.operator == "not" else len(operands) < 2)):
                raise ValueError("Logic operators require distinct, earlier operands and valid arity")
            group_id = ids[group.id] = f"{identifier}-group-{group.id}"
            descendants = set()
            for operand in operands:
                child = ancestry[operand] | {operand}
                if not descendants.isdisjoint(child):
                    raise ValueError("A guard must not reuse a fact through another operand")
                descendants.update(child)
            ancestry[group.id] = descendants
            operators.add(group.operator)
            expressions.append(_operation(group_id, package, group.operator, [ids[operand] for operand in operands]))
        if guard.root not in ids or ancestry[guard.root] | {guard.root} != ids.keys():
            raise ValueError("Logic guard has an unknown root or unused inputs")
        _verify_partition(quote, operators, seen_spans)
        for pattern, operator in _CONNECTIVES:
            if operator in operators:
                recognized_connectives.update((quote["start"] + m.start(), quote["start"] + m.end(), operator)
                                              for m in pattern.finditer(quote["exact"]))
        expressions.append(_atom(identifier, package, GUARD, [_source(QUOTE, quoted), _ref(FORMULA, ids[guard.root])]))
        groups[qualifier.kind].append(identifier)
    # Check the accepted introducing statements and selected item. Text before
    # or after an introducing statement can describe an independent rule.
    checked = [resolve_text_selector(reading, arg["value"]["selector"])
               for arg in arguments if arg["role"] == NS + "scope"]
    item = by_id[chain[-1] if chain else rule.target.passage]
    target = resolve_text_selector(reading, arguments[0]["value"]["selector"])
    target_clause = target["exact"].rstrip("。．.！？!? \t\n")
    operative_exclusion = (rule.status == "asserted" and rule.modality == "prohibited"
                           and not _CLAUSE_BOUNDARY.search(target_clause) and "ただし" not in target_clause)
    for span in checked:
        _verify_scope(span, target, recognized_connectives, spans_by_kind, operative_exclusion=operative_exclusion, lead=True)
    _verify_scope({"exact": item.text, "start": item.start}, target, recognized_connectives, spans_by_kind,
                  operative_exclusion=operative_exclusion)
    for kind, role, operator in (("condition", REQUIRES, "and"), ("exception", EXCLUDES, "or")):
        ids = groups[kind]
        if ids:
            root = ids[0]
            if len(ids) > 1:
                root = f"{id}-{kind}"
                expressions.append(_operation(root, package, operator, ids))
            references.append(_ref(role, root))
    return expressions, references


def inspect_logic(action, trace, source_records):
    """Read the stored graph and bind every cited atom or guard to its original span."""
    roots = {arg["role"].removeprefix(NS): arg["value"]["expression_id"] for arg in action["arguments"]
             if arg["role"] in (REQUIRES, EXCLUDES) and arg["value"]["kind"] == "expression"}
    if not roots:
        return None
    expressions = {e["id"]: e for e in trace["expressions"]}
    anchors = {(a["expression_id"], a["position"]): a for a in trace["argument_anchors"]}
    nodes = {}
    pending = list(roots.values())
    while pending:
        identity = pending.pop()
        if identity in nodes:
            continue
        expression = expressions[identity]
        operator = expression["operator"]
        if operator in ("and", "or", "not"):
            node = {"id": identity, "operator": operator, "operands": expression["operands"]}
            pending.extend(node["operands"])
        elif expression["predicate"] in (FACT, GUARD):
            node = {"id": identity, "operator": "fact" if expression["predicate"] == FACT else "guard"}
            for i, argument in enumerate(expression["arguments"]):
                if argument["role"] == QUOTE and (identity, i) in anchors:
                    anchor = anchors[identity, i]
                    if anchor["node_id"] not in source_records:
                        raise ValueError("Logic anchor is not in the inspected source records")
                    node["quote"] = {k: anchor[k] for k in ("node_id", "field", "start", "end", "exact", "occurrence")}
                if argument["role"] == LABEL and argument["value"]["kind"] == "literal":
                    node["label"] = argument["value"]["lexical"]
                if argument["role"] == FORMULA and argument["value"]["kind"] == "expression":
                    node["operands"] = [argument["value"]["expression_id"]]
                    pending.extend(node["operands"])
            if "quote" not in node or ("label" if node["operator"] == "fact" else "operands") not in node:
                raise ValueError("Logic node has no grounded fact or formula")
        else:
            raise ValueError("Unsupported logic node")
        nodes[identity] = node
    return {**roots, "nodes": [nodes[identity] for identity in sorted(nodes)]}


def evaluate_logic(logic, facts):
    """Return Strong Kleene truth values for the stored rule and input facts."""
    nodes = {node["id"]: node for node in logic["nodes"]}
    expected = {node["id"] for node in nodes.values() if node["operator"] == "fact"}
    if not isinstance(facts, dict) or facts.keys() - expected or any(type(v) is not bool and v is not None for v in facts.values()):
        raise ValueError("Facts must map this claim's fact IDs to true, false or null")

    @lru_cache(maxsize=None)
    def truth(id):
        node = nodes[id]
        operator = node["operator"]
        if operator == "fact":
            return facts.get(id)
        values = [truth(child) for child in node["operands"]]
        if operator == "guard":
            return values[0]
        if operator == "not":
            return None if values[0] is None else not values[0]
        decisive = operator == "or"
        if decisive in values:
            return decisive
        return None if None in values else not decisive

    required = truth(logic["requires"]) if "requires" in logic else True
    excluded = truth(logic["excludes"]) if "excludes" in logic else False
    applies = False if required is False or excluded is True else None if required is None or excluded is None else True
    return {"requires": required, "excludes": excluded, "condition_result": applies,
            "facts": {key: facts.get(key) for key in sorted(expected)}}
