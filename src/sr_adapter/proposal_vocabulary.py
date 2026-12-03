"""Compile a vocabulary within one model proposal. References keep their exact IRIs."""
from collections import defaultdict

STRICT = "strict"
REGISTRY = "proposal-registry/1"
_MAX_REFERENCE_EXAMPLES = 16


class VocabularyConflict(ValueError):
    """Incompatible declarations stay available for inspection and manual review."""

    def __init__(self, conflicts, reference_audit=None):
        super().__init__("Vocabulary declarations could not be compiled")
        self.diagnostic = {"policy": REGISTRY, "conflicts": conflicts}
        if reference_audit is not None:
            self.diagnostic["expression_reference_audit"] = reference_audit


def _expression_references(expressions):
    for i, expression in enumerate(expressions):
        base = f"/overlay/expressions/{i}"
        if expression.predicate is not None:
            yield "predicate", expression.predicate, f"{base}/predicate"
        for j, argument in enumerate(expression.arguments):
            arg = f"{base}/arguments/{j}"
            yield "argument_role", argument.role, f"{arg}/role"
            if argument.value.kind == "term":
                yield "term_value", argument.value.iri, f"{arg}/value/iri"


def _reference_audit(expressions, declared, conflicted):
    # Keep complete occurrence counts, but cap repeated source identifiers and
    # pointers separately for each failure and slot so a rare missing predicate
    # stays visible even when hundreds of generic arguments are ambiguous.
    findings = {reason: {slot: {"count": 0, "examples": []}
                         for slot in ("predicate", "argument_role", "term_value")}
                for reason in ("conflicted", "undeclared")}
    for slot, iri, pointer in _expression_references(expressions):
        if iri in conflicted:
            reason = "conflicted"
        elif iri not in declared:
            reason = "undeclared"
        else:
            continue
        bucket = findings[reason][slot]
        bucket["count"] += 1
        if len(bucket["examples"]) < _MAX_REFERENCE_EXAMPLES:
            bucket["examples"].append({"iri": iri, "pointer": pointer})
    return {"scope": "/overlay/expressions", "example_limit_per_slot": _MAX_REFERENCE_EXAMPLES, **findings}


def compile_vocabulary(terms, *, expressions=None):
    """Accept validated Term objects. Keep original positions and all differing notes."""
    groups = defaultdict(list)
    for index, term in enumerate(terms):
        groups[term.iri].append((index, term))

    compiled, repetitions, conflicts = [], [], []
    for iri, occurrences in sorted(groups.items()):
        first = occurrences[0][1]
        declaration = first.model_dump()
        if len(occurrences) > 1:
            positions = [{"index": index, "kind": term.kind, "label": term.label, "description": term.description}
                         for index, term in occurrences]
            record = {"iri": iri, "declarations": positions}
            differences = [field for field in ("kind", "label")
                           if any(getattr(term, field) != getattr(first, field) for _, term in occurrences)]
            if differences:
                conflicts.append({**record, "reason": "incompatible_declarations", "fields": differences})
                continue
            # Descriptions are annotations. Keep their separate original strings
            # in the review and expose every distinct nonempty note to SQL readers.
            notes = sorted({term.description for _, term in occurrences if term.description})
            description = "\n\n".join(notes)
            if len(description) > 65536:  # Term.description's existing Text bound.
                conflicts.append({**record, "reason": "description_limit", "fields": ["description"]})
                continue
            declaration["description"] = description
            repetitions.append({**record, "distinct_notes": len(notes), "review_notes": len(notes) > 1})
        compiled.append(declaration)

    if conflicts:
        audit = None if expressions is None else _reference_audit(expressions, groups, {c["iri"] for c in conflicts})
        raise VocabularyConflict(conflicts, audit)
    return compiled, {"policy": REGISTRY, "declaration_count": len(terms), "term_count": len(compiled),
        "repeated_iri_count": len(repetitions), "repetitions": repetitions}
