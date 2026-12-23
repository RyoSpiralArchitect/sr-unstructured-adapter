"""Short, session-local display labels for the provider's proof questions.

The question loop retains its exact handles. Wire logs keep both sides of
the translation. A label is assigned only after a successful inspection,
in first-open order, so a new earlier-sorting claim cannot shift an old one.
"""

import re

from .ontology_proof_tools import EVIDENCE_TOOL
from .ontology_response import citation_catalog

_INLINE = re.compile(r"(?<![a-zA-Z0-9_])cite_[a-zA-Z0-9_]+")


def provider_labels(request):
    """Prepare the provider's private request copy, leaving the saved contract intact."""
    if "next_inspections" not in request:
        return {}
    request["guidance"] += (
        " On the final turn put text and citations together INSIDE answer. Only actions and answer "
        "belong at the top level. Copy short citation labels exactly. If citing inline use [cite_NNN] "
        "and include that same label in the appropriate citation array."
    )
    contract = request["response_contract"]
    labels = {}
    for step in request["history"]:
        item = step["result"]
        if step["action"]["name"] not in (EVIDENCE_TOOL, "inspect_ontology") or item["status"] != "complete":
            continue
        handle = next(iter(citation_catalog([item])))
        label = labels.setdefault(handle, f"cite_{len(labels) + 1:03d}")
        if step["action"]["name"] == EVIDENCE_TOOL:
            # The catalog already carries the full pinned scope.
            item["handle"] = label
            item.pop("reference")
    props = contract["response_schema"]["properties"]["answer"]["anyOf"][1]["properties"]
    for name, field in (("citation_catalog", "citations"), ("supplemental_catalog", "supplemental_citations")):
        if contract.get(name):
            contract[name] = {labels[key]: ref for key, ref in contract[name].items()}
            props[field]["items"]["enum"] = list(contract[name])
    return {label: handle for handle, label in labels.items()}


def expand_labels(response, labels, event):
    """Translate exact labels only. Preserve unknowns for the regular review path."""
    if (not labels or type(response) is not dict or response.get("actions") != []
            or type(response.get("answer")) is not dict):
        return response
    answer = response["answer"]
    # The provider sometimes emits just the arrays one level too high.
    # Accept only a single, unambiguous final shape. Never repair actions,
    # conflicting copies of a field or a missing citation by inference.
    if (set(answer) == {"text"} and set(response) in (
        {"actions", "answer", "citations"}, {"actions", "answer", "citations", "supplemental_citations"},
    )):
        answer = {**answer, **{k: v for k, v in response.items() if k.endswith("citations")}}
        response = {"actions": [], "answer": answer}
        event["citation_arrays_moved_into_answer"] = True
    listed = set()
    for field in ("citations", "supplemental_citations"):
        if type(answer.get(field)) is list:
            listed.update(v for v in answer[field] if type(v) is str)
            answer[field] = [labels.get(v, v) if type(v) is str else v for v in answer[field]]
    if type(answer.get("text")) is str:
        def expand(match):
            label = match[0]
            if label not in labels or label not in listed:
                event.setdefault("unlinked_inline_labels", []).append(label)
                return label
            return labels[label]

        answer["text"] = _INLINE.sub(expand, answer["text"])
    return response
