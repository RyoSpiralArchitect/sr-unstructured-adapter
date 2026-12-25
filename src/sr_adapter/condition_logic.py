"""Compile quoted guards and evaluate their Boolean expressions over supplied facts."""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Annotated, Literal

from pydantic import Field

from .condition_scope import EXCLUSIVE_QUALIFIER, EXPLICIT_AND, EXPLICIT_NEGATION, EXPLICIT_OR, EXPLICIT_XOR, verify_explicit_scope
from .relation_semantics import Name, Term, XSD, _Model, resolve_text_selector
from .rule_passages import pdf_layout_fold, pdf_layout_offsets, pdf_marker_end


LOGIC_VERSION = 12
SCOPED_LOGIC_VERSION = 13
BOUNDARY_LOGIC_VERSION = 14
NS = "urn:sr:grounded-rule:"
FACT, GUARD = NS + "fact", NS + "guard"
REQUIRES, EXCLUDES = NS + "requires", NS + "excludes"
QUOTE, LABEL, FORMULA = NS + "quote", NS + "label", NS + "formula"
REVIEW_CODE, REVIEW_REASON, REVIEW_SOURCE = (NS + role for role in ("condition-review-code", "condition-review-reason", "condition-review-source"))
_ALTERNATIVE = re.compile(r"または|又は|もしくは|若しくは|あるいは|いずれか|\bor\b", re.I)
_ALTERNATIVE_SEPARATOR = re.compile(r"または|又は|もしくは|若しくは|あるいは|\bor\b", re.I)
_CONJUNCTION = re.compile(r"両方|双方|かつ|および|及び|\bboth\b|\band\b", re.I)
_CONJUNCTION_SEPARATOR = re.compile(r"かつ|および|及び|\band\b", re.I)
_CONNECTIVES = ((_ALTERNATIVE, "or"), (_CONJUNCTION, "and"))
_SCOPED_ALTERNATIVE = re.compile(f"{_ALTERNATIVE.pattern}|{EXPLICIT_OR.pattern}", re.I)
_SCOPED_CONJUNCTION = re.compile(f"{_CONJUNCTION.pattern}|{EXPLICIT_AND.pattern}", re.I)
_SCOPED_CONNECTIVES = ((_SCOPED_ALTERNATIVE, "or"), (_SCOPED_CONJUNCTION, "and"))
_BOUNDARY_CONNECTIVES = (*_SCOPED_CONNECTIVES, (EXPLICIT_XOR, "xor"))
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
_DENIED = r"(?:と(?:まで)?は(?:言え(?:ない|ません)|限(?:らない|りません))|(?:もの|わけ)では(?:ない|ありません))"
_NEGATED_LIMIT = re.compile(rf"場合に限(?:りません|らない|らず|る{_DENIED})")
_LIMIT_END = rf"(?!{_NEGATED_LIMIT.pattern})場合に限(?:ります|り|る)(?!ます|ません)"
_QUOTED_REQUIREMENT = re.compile(rf"(?:条件\s*)?「\s*(?P<core>[^「」。！？]{{1,2048}}?)\s*」\s*を満たす\s*{_LIMIT_END}")
_CASE_LIMIT = re.compile(rf"(?:の\s*|を満たす\s*|が成立する\s*)?{_LIMIT_END}")
_SPACE = re.compile(r"\s*")
_UNSUPPORTED_OPERATOR = re.compile(r"[⊕⇒⇔]")
_UNSUPPORTED_BOUNDARY_OPERATOR = re.compile(r"[⇒⇔]")
_ADDITIONAL_REQUIREMENT = re.compile(r"ことを(?:条件|要件)と(?:する|します)(?!ものでは|とは限)")
_ADDITIONAL_EXCLUSION = re.compile(r"(?:対象に含め|適用し)(?:ない|ません)")
_BOUNDARY_EXCEPTION_END = re.compile(r"は(?:(?:対象外|適用外)(?:とする|とします|です)?|(?:対象に含め|適用し)(?:ない|ません))$")
_EXCEPTION_INTRODUCTION = re.compile(r"\s*ただし[、，,]?\s*")
_CHOICE_CONTINUATION = re.compile(
    rf"のみならず|だけでなく|(?:のみ|だけ)(?:{_DENIED}|にとどまら(?:ない|ず)|に限定され(?:ない|ません))"
)
_UNDELIMITED_ALTERNATIVE = re.compile(r"(?:いずれ|どちら)か")
Alias = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")]


class ConditionBoundaryError(ValueError):
    def __init__(self, code, reason, start, end):
        super().__init__(reason)
        self.code = code
        self.span = start, end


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


class BoundaryFormulaProposal(FormulaProposal):
    operator: Literal["and", "or", "not", "xor"]


class BoundaryGuardProposal(GuardProposal):
    formulas: list[BoundaryFormulaProposal] = Field(max_length=24)


def logic_terms(*, boundary_logic=False):
    kinds = [(FACT, "relation"), (GUARD, "relation")]
    kinds.extend((iri, "role") for iri in (REQUIRES, EXCLUDES, QUOTE, LABEL, FORMULA))
    if boundary_logic:
        kinds.extend((iri, "role") for iri in (REVIEW_CODE, REVIEW_REASON, REVIEW_SOURCE))
    return [Term(iri=iri, kind=kind, label=iri.removeprefix(NS)) for iri, kind in kinds]


def _atom(id, package, predicate, arguments):
    return {"id": id, "package_id": package, "operator": "atom", "predicate": predicate, "arguments": arguments}


def _operation(id, package, operator, operands):
    return {"id": id, "package_id": package, "operator": operator, "operands": operands}


def _ref(role, id):
    return {"role": role, "value": {"kind": "expression", "expression_id": id}}


def _source(role, value):
    return {"role": role, "value": value}


def _literal(role, lexical):
    return {"role": role, "value": {"kind": "literal", "lexical": lexical, "datatype": XSD + "string", "language": None}}


def condition_review_arguments(arguments, *, code, reason, reading, passages, source_id, span=None):
    result = [_literal(REVIEW_CODE, code), _literal(REVIEW_REASON, reason)]
    if span is not None:
        left, right = span
        for passage in passages:
            if passage.start <= left < right <= passage.start + len(passage.text):
                selector = passage.select_span(reading, left - passage.start, right - passage.start)
                result.append(_source(REVIEW_SOURCE, {"kind": "source", "node_id": source_id, "selector": selector}))
                break
    if len(result) == 2:
        result.extend(_source(REVIEW_SOURCE, arg["value"]) for arg in arguments
                      if arg["role"] in (NS + "condition", NS + "exception"))
    return result


def _clause_start(text, left):
    boundary = max((m.end() for m in _CLAUSE_BOUNDARY.finditer(text, 0, left)), default=0)
    return _SPACE.match(text, max(boundary, pdf_marker_end(text))).end()


def extend_condition_quote(reading, passage, selector):
    """Include a written condition boundary when the full expression was cited."""
    span = resolve_text_selector(reading, selector)
    left, right = span["start"] - passage.start, span["end"] - passage.start
    for wrapper in _QUOTED_REQUIREMENT.finditer(passage.text):
        core_left, core_right = wrapper.span("core")
        if wrapper.start() <= left <= core_left < core_right <= right <= wrapper.end():
            return passage.select_span(reading, wrapper.start(), wrapper.end())
    suffix = _CASE_LIMIT.match(passage.text, _SPACE.match(passage.text, right).end())
    if suffix is not None and _clause_start(passage.text, left) == left:
        return passage.select_span(reading, left, suffix.end())
    return selector


def _scoped_intervals(quote, qualifier_kind, facts, formulas, root, operators, *, boundary_logic=False):
    text = quote["exact"]
    syntax = text
    if boundary_logic:
        syntax = text.rstrip()
        if syntax.endswith(("。", "．", ".")):
            syntax = syntax[:-1].rstrip()
    left, right = 0, len(text)
    checked_syntax = False
    if qualifier_kind == "condition":
        wrapper = _QUOTED_REQUIREMENT.fullmatch(syntax)
        suffix = _CASE_LIMIT.search(syntax) if wrapper is None else None
        if wrapper is not None:
            left, right = wrapper.span("core")
            checked_syntax = True
        elif suffix is not None and suffix.end() == len(syntax):
            right = len(syntax[:suffix.start()].rstrip())
            checked_syntax = True
    if boundary_logic and not checked_syntax:
        folded = pdf_layout_fold(syntax)
        pattern = _ADDITIONAL_REQUIREMENT if qualifier_kind == "condition" else _BOUNDARY_EXCEPTION_END
        suffix = pattern.search(folded)
        if suffix is not None and suffix.end() == len(folded):
            intro = _EXCEPTION_INTRODUCTION.match(folded) if qualifier_kind == "exception" else None
            left, right = pdf_layout_offsets(syntax, intro.end() if intro is not None else 0, suffix.start())
            right = len(text[:right].rstrip())
            checked_syntax = True
    core = text[left:right]
    folded = pdf_layout_fold(core)
    mixed = _SCOPED_ALTERNATIVE.search(folded) and _SCOPED_CONJUNCTION.search(folded)
    extended = any(not legacy.fullmatch(cue[0]) for pattern, legacy in ((EXPLICIT_AND, _CONJUNCTION), (EXPLICIT_OR, _ALTERNATIVE))
                   for cue in pattern.finditer(folded))
    explicit = (checked_syntax or mixed or extended or EXPLICIT_NEGATION.search(folded)
                or "not" in operators or re.search(r"[()（）]", core))
    exclusive = boundary_logic and (EXPLICIT_XOR.search(folded) or EXCLUSIVE_QUALIFIER.search(folded) or "xor" in operators)
    explicit = explicit or exclusive or (core != folded and any(p.search(folded) for p, _ in _SCOPED_CONNECTIVES))
    if not explicit:
        _verify_partition(quote, operators, facts.values())
        return None
    offset = quote["start"] + left
    spans = {id: (first - offset, last - offset) for id, (first, last) in facts.items()}
    try:
        if folded != core:
            # Parse through PDF line wraps, but store all evidence in raw coordinates.
            normalized = {}
            for identity, (first, last) in spans.items():
                if not 0 <= first < last <= len(core):
                    raise ValueError("Fact is outside the condition")
                left = len(pdf_layout_fold(core[:first + 1])) - 1
                right = len(pdf_layout_fold(core[:last]))
                if pdf_layout_offsets(core, left, right) != (first, last):
                    raise ValueError("Fact crosses a layout gap")
                normalized[identity] = left, right
            scope = verify_explicit_scope(folded, normalized, formulas, root, boundary_logic=boundary_logic)
            verified = {key: pdf_layout_offsets(core, *value) for key, value in scope.items()}
        else:
            verified = verify_explicit_scope(core, spans, formulas, root, boundary_logic=boundary_logic)
    except ValueError as error:
        if not boundary_logic:
            raise
        code = "exclusive_scope_unverified" if exclusive else "source_scope_unverified"
        raise ConditionBoundaryError(code, str(error), quote["start"], quote["end"]) from error
    return {id: (offset + first, offset + last) for id, (first, last) in verified.items() if id in formulas}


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


def _source_cues(pattern, text, *, folded):
    """Scan the same reading used for parsing, returning raw source intervals."""
    for match in pattern.finditer(pdf_layout_fold(text) if folded else text):
        group = match.lastgroup if pattern is _EXCLUSION else None
        span = match.span(group or 0)
        left, right = pdf_layout_offsets(text, *span) if folded else span
        yield match, left, right


def _verify_boundary_scope(span, target, guards, exclusive_spans, *, operative_exclusion):
    text, offset = span["exact"], span["start"]
    all_guards = guards["condition"] + guards["exception"]
    checks = (
        (_NEGATED_LIMIT, (), "negative_limit", "An explicitly negated limit requires review"),
        (_UNSUPPORTED_BOUNDARY_OPERATOR, (), "unsupported_operator", "An unsupported source connective requires review"),
        (_CHOICE_CONTINUATION, (), "source_scope_unverified", "A continuation changes the meaning of the preceding condition"),
        (EXCLUSIVE_QUALIFIER, exclusive_spans, "exclusive_scope_unverified", "An exclusive choice needs a verified binary scope"),
        (EXPLICIT_XOR, exclusive_spans, "exclusive_scope_unverified", "An exclusive choice needs a verified binary scope"),
        (_UNDELIMITED_ALTERNATIVE, exclusive_spans, "source_scope_unverified", "This written alternative has no verified operand boundaries"),
        (_ADDITIONAL_REQUIREMENT, guards["condition"], "missing_requirement", "A written requirement is outside its condition guard"),
        (_LIMIT, guards["condition"], "missing_requirement", "A written limit is outside its condition guard"),
        (_ADDITIONAL_EXCLUSION, guards["exception"], "missing_exclusion", "A written exclusion is outside its exception guard"),
        (_EXCLUSION, guards["exception"], "missing_exclusion", "A written exclusion is outside its exception guard"),
        (EXPLICIT_NEGATION, all_guards, "unbound_negation", "A written negation is outside its guard"),
    )
    for pattern, allowed, code, reason in checks:
        for match, left, right in _source_cues(pattern, text, folded=True):
            start, end = offset + left, offset + right
            if pattern is _LIMIT and match[0] == "のみ" and any(first <= start < end <= last for first, last in exclusive_spans):
                continue
            operative_cue = pattern is _ADDITIONAL_EXCLUSION or (pattern is _EXCLUSION and match.lastgroup == "bare")
            if (operative_cue and operative_exclusion
                    and target["start"] <= start < end <= target["end"]):
                continue
            clause_start = start
            if code in ("missing_requirement", "missing_exclusion"):
                clause_start = offset + _clause_start(text, left)
            checked_start = clause_start if pattern in (_ADDITIONAL_REQUIREMENT, _ADDITIONAL_EXCLUSION) else start
            if any(first <= checked_start < end <= last for first, last in allowed):
                continue
            raise ConditionBoundaryError(code, reason, clause_start, end)


def _verify_scope(span, target, connectives, guards, *, operative_exclusion, lead=False, scoped_logic=False,
                  boundary_logic=False, exclusive_spans=()):
    text, offset = span["exact"], span["start"]
    if scoped_logic and _NEGATED_LIMIT.search(pdf_layout_fold(text)):
        raise ValueError("An explicitly negated limit requires review")
    if scoped_logic and not boundary_logic and _UNSUPPORTED_OPERATOR.search(text):
        raise ValueError("An unsupported source connective requires review")
    restriction_clauses = []
    for pattern, kind, reason in (
        (_LIMIT, "condition", "An explicit scope limit is missing from the formula"),
        (_EXCLUSION, "exception", "An explicit item or provision exclusion is missing from the formula"),
    ):
        for cue, left, right in _source_cues(pattern, text, folded=scoped_logic):
            start, end = offset + left, offset + right
            if pattern is _LIMIT and cue[0] == "のみ" and any(first <= start < end <= last for first, last in exclusive_spans):
                continue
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
    if scoped_logic:
        for pattern, accepted in ((_QUOTED_REQUIREMENT, guards["condition"]),
                                  (EXPLICIT_NEGATION, guards["condition"] + guards["exception"])):
            for _, left, right in _source_cues(pattern, text, folded=True):
                start, end = offset + left, offset + right
                if not any(first <= start < end <= last for first, last in accepted):
                    raise ValueError("An explicit condition or negation is outside its guard")
    # A lead can name multiple actions. Keep the stricter connective check for
    # terminal and standalone provisions, where the target may swallow a guard.
    action_only = lead and not (_CLAUSE_BOUNDARY.search(target["exact"]) or _CONDITIONAL_TARGET.search(target["exact"]))
    patterns = _BOUNDARY_CONNECTIVES if boundary_logic else _SCOPED_CONNECTIVES if scoped_logic else _CONNECTIVES
    for pattern, operator in patterns:
        for _, left, right in _source_cues(pattern, text, folded=scoped_logic):
            start, end = offset + left, offset + right
            if (start, end, operator) in connectives:
                continue
            if (action_only and target["start"] <= start < end <= target["end"]
                    and not any(left < end and start < right for left, right in restriction_spans)):
                continue
            raise ValueError("An explicit connective in the item is missing from the formula")


def compile_logic(rule, *, id, package, source_id, record, by_id, chain, arguments, scoped_logic=False, boundary_logic=False):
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
    exclusive_spans = []
    recognized_connectives = set()
    reading = record["text"]
    offset = 1 + len(rule.subjects) + len(rule.details)
    for i, guard in sorted(guards.items()):
        qualifier = rule.qualifiers[i]
        passage = by_id[qualifier.passage]
        quoted = arguments[offset + i]["value"]
        quote = resolve_text_selector(reading, quoted["selector"])
        if scoped_logic and any(first < quote["end"] and quote["start"] < last
                                for spans in spans_by_kind.values() for first, last in spans):
            raise ValueError("Source-scoped guards cannot overlap")
        if scoped_logic and qualifier.kind == "condition" and _CASE_LIMIT.search(pdf_layout_fold(quote["exact"])):
            raw_start = quote["start"] - passage.start
            start = _clause_start(passage.text, raw_start)
            if start < raw_start:
                raise ConditionBoundaryError("missing_requirement", "A condition starts inside its written clause",
                                             passage.start + start, quote["end"])
        spans_by_kind[qualifier.kind].append((quote["start"], quote["end"]))
        identifier = f"{id}-q{i + 1}"
        ids, ancestry, fact_spans = {}, {}, {}
        seen_spans = set()
        for fact in guard.facts:
            span = resolve_text_selector(quote["exact"], {"kind": "text", "exact": fact.exact, "occurrence": fact.occurrence})
            left, right = quote["start"] + span["start"], quote["start"] + span["end"]
            if fact.id in ids or (left, right) in seen_spans or not fact.label.strip() or not fact.exact.strip():
                raise ValueError("Logic facts must have distinct IDs and source spans")
            seen_spans.add((left, right))
            fact_spans[fact.id] = (left, right)
            ids[fact.id] = f"{identifier}-fact-{fact.id}"
            ancestry[fact.id] = set()
        operators = set()
        for group in guard.formulas:
            operands = group.operands
            if (group.id in ids or len(operands) != len(set(operands)) or not set(operands) <= ids.keys()
                    or (len(operands) != 1 if group.operator == "not" else len(operands) < 2)
                    or (group.operator == "xor" and len(operands) != 2)):
                raise ValueError("Logic operators require distinct, earlier operands and valid arity")
            ids[group.id] = f"{identifier}-group-{group.id}"
            descendants = set()
            for operand in operands:
                child = ancestry[operand] | {operand}
                if not descendants.isdisjoint(child):
                    raise ValueError("A guard must not reuse a fact through another operand")
                descendants.update(child)
            ancestry[group.id] = descendants
            operators.add(group.operator)
        if guard.root not in ids or ancestry[guard.root] | {guard.root} != ids.keys():
            raise ValueError("Logic guard has an unknown root or unused inputs")
        intervals = None
        if scoped_logic:
            formulas = {group.id: (group.operator, group.operands) for group in guard.formulas}
            intervals = _scoped_intervals(quote, qualifier.kind, fact_spans, formulas, guard.root, operators,
                                          boundary_logic=boundary_logic)
        else:
            _verify_partition(quote, operators, seen_spans)
        for fact in guard.facts:
            left, right = fact_spans[fact.id]
            selector = passage.select_span(reading, left - passage.start, right - passage.start)
            lexical = fact.exact if intervals is not None else fact.label
            label = _literal(LABEL, lexical)
            anchor = _source(QUOTE, {"kind": "source", "node_id": source_id, "selector": selector})
            expressions.append(_atom(ids[fact.id], package, FACT, [label, anchor]))
        for group in guard.formulas:
            group_id = ids[group.id]
            operands = [ids[operand] for operand in group.operands]
            if intervals is None:
                expressions.append(_operation(group_id, package, group.operator, operands))
                continue
            operation_id = f"{identifier}-operation-{group.id}"
            left, right = intervals[group.id]
            if group.operator == "xor":
                exclusive_spans.append((left, right))
            selector = passage.select_span(reading, left - passage.start, right - passage.start)
            anchor = _source(QUOTE, {"kind": "source", "node_id": source_id, "selector": selector})
            expressions.append(_operation(operation_id, package, group.operator, operands))
            expressions.append(_atom(group_id, package, GUARD, [anchor, _ref(FORMULA, operation_id)]))
        patterns = _BOUNDARY_CONNECTIVES if boundary_logic else _SCOPED_CONNECTIVES if scoped_logic else _CONNECTIVES
        for pattern, operator in patterns:
            if operator in operators or (boundary_logic and intervals is not None):
                recognized_connectives.update((quote["start"] + left, quote["start"] + right, operator)
                                              for _, left, right in _source_cues(pattern, quote["exact"], folded=scoped_logic))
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
        if boundary_logic:
            _verify_boundary_scope(span, target, spans_by_kind, exclusive_spans, operative_exclusion=operative_exclusion)
        _verify_scope(span, target, recognized_connectives, spans_by_kind, operative_exclusion=operative_exclusion,
                      lead=True, scoped_logic=scoped_logic, boundary_logic=boundary_logic, exclusive_spans=exclusive_spans)
    span = {"exact": item.text, "start": item.start}
    if boundary_logic:
        _verify_boundary_scope(span, target, spans_by_kind, exclusive_spans, operative_exclusion=operative_exclusion)
    _verify_scope(span, target, recognized_connectives, spans_by_kind, operative_exclusion=operative_exclusion,
                  scoped_logic=scoped_logic, boundary_logic=boundary_logic, exclusive_spans=exclusive_spans)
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
        if operator in ("and", "or", "not", "xor"):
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
        if operator == "xor":
            return None if None in values else values[0] != values[1]
        decisive = operator == "or"
        if decisive in values:
            return decisive
        return None if None in values else not decisive

    required = truth(logic["requires"]) if "requires" in logic else True
    excluded = truth(logic["excludes"]) if "excludes" in logic else False
    applies = False if required is False or excluded is True else None if required is None or excluded is None else True
    return {"requires": required, "excludes": excluded, "condition_result": applies,
            "facts": {key: facts.get(key) for key in sorted(expected)}}
