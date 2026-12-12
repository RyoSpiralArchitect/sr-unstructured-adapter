"""Check an opt-in approval proposal against its whole source provision.

These are rule effects in a simulation, never observations of a real decision.
The proposed kind has no authority to select a state variable or supply a value.
"""
import re

from .rule_passages import numbered_pdf, passages, pdf_layout_fold

# A positive decision and deemed approval have the same effective value but
# different provenance. In particular, deeming is not an execution event.
_FORMS = {
    "permission": ("承認できる", None),
    "execution": ("承認する", True),
    "deemed": ("承認したものとみなす", True),
    "revocation": ("承認を取り消す", False),
}
# Deliberately small grammar for direct provisions. Keep unknown modifiers
# out of the verb, even if the proposal selected just a plausible suffix.
_NOUN = r"[一-鿿々ァ-ヺーA-Za-z0-9０-９]{1,40}"
_PARTICIPANTS = re.compile(rf"(?:{_NOUN}(?:は|が))?(?:(?:この|当該)?(?P<object>{_NOUN})(?:を|の))?")
_NONOPERATIVE = re.compile(r"草案|試案|原案|素案|案文|記載例|文例|予定|検討中|未確定|仮定|[「」『』“”\"（(]案")
_APPROVAL_CONDITIONS = frozenset(("承認済み", "承認済"))


def _body_start(block):
    markers = block.location.get("markers", ())
    if not markers:
        return 0
    if len(markers) != 1 or not block.text.lstrip().startswith(markers[0]):
        return None
    return block.text.index(markers[0]) + len(markers[0])


def _approval_condition(quote, records):
    """Check both neighbours in the full original reading, not just the proposed guard.

    A substring of 特別承認済み or 他部門の承認済み must never become a
    consumer of ordinary approval, even if both fact and guard were cropped.
    """
    if pdf_layout_fold(quote["exact"].strip()) not in _APPROVAL_CONDITIONS:
        return False
    source = next(r for r in records if r["node_id"] == quote["node_id"])
    for block in passages(source["record"], source["table"]):
        start, end = quote["start"] - block.start, quote["end"] - block.start
        if not 0 <= start < end <= len(block.text):
            continue
        body = _body_start(block)
        if body is None or start < body or block.text[start:end] != quote["exact"]:
            return False
        left = pdf_layout_fold(block.text[body:start].strip())
        right = pdf_layout_fold(block.text[end:].strip())
        left = left.rstrip("（(").removesuffix("条件「")
        starts_atom = not left or left.endswith(("かつ", "または", "又は", "ただし", "ただし、"))
        return starts_atom and right.startswith((
            "の場合", "である場合", "を条件", "かつ", "または", "又は", "」", "）", ")", "は対象外",
        ))
    return False


def _matches(block, rule, verb):
    target = rule["target"]
    left, right = target["start"], target["end"]
    body = _body_start(block)
    if body is None or left < body or block.text[left:right] != target["exact"]:
        return False
    # Check the entire occurrence. A model may omit a subject or object from
    # its target, but may not crop the condition or hide a predicate ending
    # in an alleged exception (e.g. 取り消す + ことができる).
    statement = block.text
    if _NONOPERATIVE.search(pdf_layout_fold(statement)):
        return False
    cursor, suffix = body, statement[right:].strip()
    for q in sorted(rule["qualifiers"], key=lambda q: q["start"]):
        start, end = q["start"], q["end"]
        if q["passage"] != block.id or statement[start:end] != q["exact"]:
            return False
        if q["kind"] == "condition" and cursor <= start < end <= left:
            if statement[cursor:start].strip("、，, \t　\n\r"):
                return False
            cursor = end
        elif q["kind"] == "exception" and start >= right:
            if statement[right:start].strip() != "。" or not q["exact"].startswith("ただし"):
                return False
            suffix = statement[end:].strip()
        else:
            return False
    target_text = pdf_layout_fold(target["exact"].strip()).removesuffix("。")
    if suffix not in ("", "。") or not target_text.endswith(verb):
        return False
    prefix = statement[cursor:left].strip("、，, \t　\n\r")
    phrase = pdf_layout_fold(prefix + target_text.removesuffix(verb))
    match = _PARTICIPANTS.fullmatch(phrase)
    return match is not None and "承認" not in (match["object"] or "")


def inspect_action(rule, value):
    """Return a verified effect or an explicit hold with the original candidate."""
    kind = rule["proposed_action"]
    claim = next(c for c in value["claims"] if c["id"] == rule["claim_id"])
    target = rule["target"]
    source = next(r for r in value["source_records"] if r["node_id"] == target["source_span"]["node_id"])
    record = source["record"]
    held = {"status": "withheld", "kind": kind, "value": None}
    if (kind not in _FORMS or claim["status"] != "asserted" or claim["basis"] != "source_interpretation"
            or claim["valid_from"] is not None or claim["valid_until"] is not None):
        return {**held, "reason": "unsupported_claim"}
    modalities = ("permitted",) if kind == "permission" else ("required", "descriptive")
    if claim["modality"] not in modalities:
        return {**held, "reason": "modality_mismatch"}
    if (not numbered_pdf(record) or "condition_review" in rule or rule.get("scope")
            or (rule["qualifiers"] and "condition_logic" not in rule)):
        return {**held, "reason": "unverified_scope"}
    block = next(b for b in passages(record, source["table"]) if b.id == target["passage"])
    verb, effective = _FORMS[kind]
    if not _matches(block, rule, verb):
        return {**held, "reason": "source_mismatch"}
    return {"status": "verified", "kind": kind, "value": effective, "passage": block.id,
            "source_span": target["source_span"]}


def resolve_actions(bindings, links, rules, inspections):
    """Derive writes afresh from pinned inspection. No value is supplied by the host."""
    actions = {}
    approval_names, other_names = set(), set()
    for item in bindings:
        if "rule" not in item:
            continue
        edge_id = item["edge_id"]
        link = rules[links[edge_id]]
        rule = link["grounded_rule"]
        records = inspections[links[edge_id]]["value"]["source_records"]
        for node in rule.get("condition_logic", {}).get("nodes", ()):
            if node["operator"] == "fact":
                names = approval_names if _approval_condition(node["quote"], records) else other_names
                names.add(item["facts"][node["id"]])
        if "action_fact" not in item:
            continue
        action = rule.get("action", {})
        if action.get("status") != "verified" or link["warnings"]:
            raise ValueError("An action binding requires a verified source action")
        name, value = item["action_fact"], action["value"]
        actions[edge_id] = {"action_kind": action["kind"], "action_fact": name,
                            "effects": {} if value is None else {name: value}}
    for action in actions.values():
        name = action["action_fact"]
        if name not in approval_names or name in other_names:
            raise ValueError("Map an action only to a fact grounded exclusively in an approval condition")
    return actions
