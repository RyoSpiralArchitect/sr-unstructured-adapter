"""Check an opt-in approval proposal against its whole source provision.

These are rule effects in a simulation, never observations of a real decision.
The proposed kind has no authority to select a state variable or supply a value.
"""
import re
from unicodedata import normalize

from .grounded_rules import ACTION_AUTHOR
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
_PARTICIPANTS = re.compile(rf"(?:(?P<subject>{_NOUN})(?:は|が))?(?:(?:この|当該)?(?P<object>{_NOUN})(?:を|の))?")
# A topic marked with は can name a circumstance, e.g. 緊急時は. Only
# recognize literal actor IDs and titles, never discard an unknown modifier.
_ACTOR = re.compile(r"(?:[A-Za-z][A-Za-z0-9]*|[甲乙丙丁]|[\wー]*(?:者|長|員|役|部|課|室|委員会|担当)[A-Za-z0-9０-９]*)")
_APPROVAL_WORD = re.compile(r"(?:明\s*示\s*)?承\s*認\s*済(?:\s*み)?")
# A delegated provision binds all four coordinates. This form is usable
# exclusively with a policy that verifies a source-authored authority path.
_OPERATION = r"[一-鿿々ァ-ヺーA-Za-z0-9]{1,40}"
_DELEGATED = re.compile(
    r"(?:担当者)?(?P<actor_id>[A-Za-z0-9]{1,40})(?:は|が)(?P<principal_id>[A-Za-z0-9]{1,40})に代わり、?"
    rf"申請(?P<object_id>[A-Za-z0-9]{{1,40}})の(?P<operation_id>{_OPERATION})(?:を|の)"
)
_NONOPERATIVE = re.compile(r"草案|試案|原案|素案|案文|記載例|文例|予定|検討中|未確定|仮定|[「」『』“”\"（(]案")
_APPROVAL_CONDITIONS = frozenset(("承認済み", "承認済"))
_TIMED_CONDITIONS = {"承認済み": "action_fact", "明示承認済み": "explicit_fact"}
_EXPIRY = re.compile(r"承認の効力は承認時点から *([1-9][0-9]{0,3}|[１-９][０-９]{0,3}) *日後に失効する。")
_DRAFT_HEADING = re.compile(r"案(?:[\s】」』）)]|$)|未承認|\bdraft\b", re.I)


def _body_start(block):
    markers = block.location.get("markers", ())
    if not markers:
        return 0
    if len(markers) != 1 or not block.text.lstrip().startswith(markers[0]):
        return None
    return block.text.index(markers[0]) + len(markers[0])


def _article_number(text):
    """Compare common positional and multiplicative printed article numbers."""
    digits = text.translate(str.maketrans("〇零一二三四五六七八九", "00123456789"))
    if digits.isdecimal():
        return digits.lstrip("0") or "0"
    units = {"万": 10000, "千": 1000, "百": 100, "十": 10}
    total, previous, factor = 0, 100000, None
    for char in digits:
        if char in units and units[char] < previous:
            previous = units[char]
            total += (factor or 1) * previous
            factor = None
        elif char in "123456789" and factor is None:
            factor = int(char)
        else:
            raise ValueError("Ambiguous approval article number")
    return str(total + (factor or 0))


def _article_key(marker):
    text = normalize("NFKC", marker)
    if not text.startswith("第"):
        return None
    main, _, suffix = text[1:].partition("条")
    return _article_number(main), _article_number(suffix[1:]) if suffix else None


def _article_body(block, blocks):
    body = _body_start(block) if block else None
    if not body or not block.location["markers"][0].startswith("第"):
        raise ValueError("Use a standalone numbered article")
    # A clean sentence may still be a draft or the lead for a nested exception.
    article = _article_key(block.location["markers"][0])
    for other in blocks:
        markers = other.location["markers"]
        if not markers:
            heading = pdf_layout_fold(other.text)
            if _NONOPERATIVE.search(heading) or _DRAFT_HEADING.search(heading):
                raise ValueError("Cannot use a draft as an approval provision")
        if other.id != block.id and markers and _article_key(markers[0]) == article:
            raise ValueError("Use a unique approval article without subparagraphs")
    return body


def _standalone_article(inspection, predicate):
    """Verify a single complete, unqualified numbered provision, including its predicate."""
    value = inspection["value"]
    rule = value.get("grounded_rule")
    if not value["author"].startswith(ACTION_AUTHOR) or not rule:
        raise ValueError("Approval provision requires a grounded v15 rule")
    claim = next((c for c in value["claims"] if c["id"] == rule["claim_id"]), None)
    if (not claim or claim["status"] != "asserted"
            or claim["basis"] != "source_interpretation" or claim["modality"] not in ("descriptive", "required")
            or claim["valid_from"] is not None or claim["valid_until"] is not None
            or rule["qualifiers"] or rule.get("scope")
            or any(key in rule for key in ("condition_logic", "condition_review", "action", "proposed_action"))):
        raise ValueError("Approval provision requires an unqualified asserted v15 rule")
    target = rule["target"]
    span = target["source_span"]
    source = next((r for r in value["source_records"] if r["node_id"] == span["node_id"]), None)
    if (not source or source["table"] != "evidence" or span["field"] != "text"
            or source["record"]["package_id"] != span["source_package_id"]
            or not numbered_pdf(source["record"])):
        raise ValueError("Use a numbered PDF provision")
    record = source["record"]
    blocks = passages(record, source["table"])
    block = next((b for b in blocks if b.id == target["passage"]), None)
    body = _article_body(block, blocks)
    left, right = target["start"], target["end"]
    reading = record["text"]
    if (not 0 <= left < right <= len(block.text) or block.text[left:right] != target["exact"]
            or span["start"] != block.start + left or span["end"] != block.start + right
            or span["exact"] != target["exact"]
            or span["occurrence"] != block.select_span(reading, left, right)["occurrence"]
            or (left and block.text[left - 1].isdigit() and block.text[left].isdigit())
            or not pdf_layout_fold(target["exact"].strip()).removesuffix("。").endswith(predicate)):
        raise ValueError("Approval target must cover the required predicate")
    end = len(block.text.rstrip())
    selector = block.select_span(reading, 0, end)
    whole = {**span, "exact": selector["exact"], "occurrence": selector["occurrence"],
             "start": block.start, "end": block.start + end}
    return pdf_layout_fold(block.text[body:].strip()), whole


def approval_validity(inspection):
    """Derive both the duration and its citation from the saved provision."""
    text, span = _standalone_article(inspection, "失効する")
    match = _EXPIRY.fullmatch(text)
    if not match or int(match[1]) > 3650:
        raise ValueError("Unsupported approval validity provision or day count")
    return int(match[1]), span


# A small, explicit form for two co-approvals on the same application.
# A suffix that changes the effect (e.g. an exception) must not disappear
# when the model quotes just the predicate. IDs are literal, never inferred.
_SIGNED = rf"([A-Za-z0-9]{{1,40}})の(明示承認|承認)（({_OPERATION})）"
_REQUIREMENT = re.compile(
    rf"({_NOUN})には、同一申請について、{_SIGNED}に加え、{_SIGNED}と{_SIGNED}の(両方|いずれか)を要する。"
    r"(実行者は全員異なるものとする。)?"
)


def approval_requirement(inspection, consumer):
    """Resolve co-approvals only for the exact action and primary level on the consumer."""
    text, span = _standalone_article(inspection, "要する")
    match = _REQUIREMENT.fullmatch(text)
    if not match:
        raise ValueError("Unsupported co-approval article")
    target, principal, level, operation, p1, l1, op1, p2, l2, op2, operator, distinct = match.groups()
    value = consumer["value"]
    rule = value["grounded_rule"]
    claim = next(c for c in value["claims"] if c["id"] == rule["claim_id"])
    quote = rule["target"]
    source = next(r for r in value["source_records"] if r["node_id"] == quote["source_span"]["node_id"])
    blocks = passages(source["record"], source["table"])
    block = next(b for b in blocks if b.id == quote["passage"])
    body = _article_body(block, blocks)
    guard = level + "済み"
    logic = rule.get("condition_logic", {})
    nodes = logic.get("nodes", [])
    facts = [n for n in nodes if n["operator"] == "fact"]
    guards = [n for n in nodes if n["operator"] == "guard"]
    if (source["table"] != "evidence" or not numbered_pdf(source["record"])
            or claim["basis"] != "source_interpretation"
            or claim["modality"] != "permitted" or claim["status"] != "asserted"
            or claim["valid_from"] is not None or claim["valid_until"] is not None
            or rule.get("scope") or "condition_review" in rule or len(rule["qualifiers"]) != 1
            or rule["qualifiers"][0]["kind"] != "condition" or len(nodes) != 2
            or len(facts) != 1 or len(guards) != 1 or guards[0]["operands"] != [facts[0]["id"]]
            or logic.get("requires") != guards[0]["id"] or "excludes" in logic
            or pdf_layout_fold(facts[0]["quote"]["exact"].strip()) != guard
            or pdf_layout_fold(block.text[body:].strip()) != f"{guard}の場合に限り、{target}を許可する。"
            or not pdf_layout_fold(quote["exact"].strip()).removesuffix("。").endswith("許可する")):
        raise ValueError("Co-approval article must match the guarded action and its approval level")

    def term(holder, kind, op):
        return {"principal_id": holder, "operation_id": op, "level": "explicit" if kind == "明示承認" else "effective"}

    terms = [term(p1, l1, op1), term(p2, l2, op2)]
    return {"principal_id": principal, "operation_id": operation, "distinct_actors": bool(distinct),
            "requires": {"all" if operator == "両方" else "any": terms}}, span


def _approval_condition(quote, records, *, timed):
    """Check both neighbours in the full original reading, not just the proposed guard.

    A substring of 特別承認済み or 他部門の承認済み must never become a
    consumer of ordinary approval, even if both fact and guard were cropped.
    """
    atom = pdf_layout_fold(quote["exact"].strip())
    role = _TIMED_CONDITIONS.get(atom) if timed else ("action_fact" if atom in _APPROVAL_CONDITIONS else None)
    if role is None:
        return None
    source = next(r for r in records if r["node_id"] == quote["node_id"])
    for block in passages(source["record"], source["table"]):
        start, end = quote["start"] - block.start, quote["end"] - block.start
        if not 0 <= start < end <= len(block.text):
            continue
        body = _body_start(block)
        if body is None or start < body or block.text[start:end] != quote["exact"]:
            return None
        left = pdf_layout_fold(block.text[body:start].strip())
        right = pdf_layout_fold(block.text[end:].strip())
        left = left.rstrip("（(").removesuffix("条件「")
        starts_atom = not left or left.endswith(("かつ", "または", "又は", "ただし", "ただし、"))
        if starts_atom and right.startswith((
            "の場合", "である場合", "を条件", "かつ", "または", "又は", "」", "）", ")", "は対象外",
        )):
            return role
    return None


def _matches(block, rule, verb, *, delegated=False):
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
    if delegated:
        match = _DELEGATED.fullmatch(phrase)
        return (match is not None and match["actor_id"] != match["principal_id"]
                and "承認" not in match["operation_id"])
    match = _PARTICIPANTS.fullmatch(phrase)
    return (match is not None and "承認" not in (match["object"] or "")
            and (not match["subject"] or _ACTOR.fullmatch(match["subject"]) is not None))


def delegated_provision(value):
    """A missing or misclassified action must not bypass an explicit proxy clause."""
    target = value["grounded_rule"]["target"]
    source = next(r for r in value["source_records"] if r["node_id"] == target["source_span"]["node_id"])
    block = next(b for b in passages(source["record"], source["table"]) if b.id == target["passage"])
    text = "".join(block.text.split())
    return "承認" in text and any(phrase in text for phrase in ("に代わり", "に代わって", "を代理し"))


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
    blocks = passages(record, source["table"])
    block = next(b for b in blocks if b.id == target["passage"])
    try:
        _article_body(block, blocks)
    except ValueError:
        return {**held, "reason": "unverified_scope"}
    verb, effective = _FORMS[kind]
    verified = {"status": "verified", "kind": kind, "value": effective, "passage": block.id,
                "source_span": target["source_span"]}
    if _matches(block, rule, verb):
        return verified
    if _matches(block, rule, verb, delegated=True):
        return {**verified, "requires_authority": True}
    return {**held, "reason": "source_mismatch"}


def _overlaps_approval(quote, records):
    record = next(r["record"] for r in records if r["node_id"] == quote["node_id"])
    return any(match.start() < quote["end"] and quote["start"] < match.end()
               for match in _APPROVAL_WORD.finditer(record["text"]))


def resolve_actions(bindings, links, rules, inspections):
    """Derive writes afresh from pinned inspection. No value is supplied by the host."""
    actions = {}
    timed = any("explicit_fact" in item for item in bindings)
    guard_roles = {}
    for item in bindings:
        if "rule" not in item:
            continue
        edge_id = item["edge_id"]
        link = rules[links[edge_id]]
        rule = link["grounded_rule"]
        records = inspections[links[edge_id]]["value"]["source_records"]
        for node in rule.get("condition_logic", {}).get("nodes", ()):
            if node["operator"] == "fact":
                role = _approval_condition(node["quote"], records, timed=timed)
                # Never let a cropped or unsupported approval guard become
                # an independent, caller-writable input alongside a valid one.
                if timed and role is None and _overlaps_approval(node["quote"], records):
                    raise ValueError("Unsupported approval guard in a timed policy")
                guard_roles.setdefault(item["facts"][node["id"]], set()).add(role)
        if "action_fact" not in item:
            continue
        action = rule.get("action", {})
        if action.get("status") != "verified" or link["warnings"]:
            raise ValueError("An action binding requires a verified source action")
        name, value = item["action_fact"], action["value"]
        actions[edge_id] = {"action_kind": action["kind"], "action_fact": name,
                            "effects": {} if value is None else {name: value}}
        if timed:
            explicit = item["explicit_fact"]
            actions[edge_id]["explicit_fact"] = explicit
            if value is not None:
                actions[edge_id]["effects"][explicit] = action["kind"] == "execution"
    for action in actions.values():
        for role in ("action_fact", "explicit_fact") if timed else ("action_fact",):
            name = action[role]
            if guard_roles.get(name) != {role}:
                raise ValueError("Map an action only to a fact grounded exclusively in an approval condition")
            if timed and any(other != name and role in roles for other, roles in guard_roles.items()):
                raise ValueError("Each timed approval condition requires a single fact name")
    return actions


# Only literal actor and application IDs have a deterministic link to the
# authority diagram. Never guess that a job title maps to a particular actor.
_SCOPED_PARTICIPANTS = re.compile(
    r"(?:(?:担当者)?(?P<actor_id>[A-Za-z0-9]{1,40})(?:は|が))?"
    r"(?:(?:この|当該)?申請(?P<object_id>[A-Za-z0-9]{1,40})?(?:を|の))?"
)


def action_constraints(inspection):
    """Read optional IDs from the entire verified action, even for a verb-only target."""
    value = inspection["value"]
    rule = value["grounded_rule"]
    target = rule["target"]
    source = next(r for r in value["source_records"] if r["node_id"] == target["source_span"]["node_id"])
    blocks = passages(source["record"], source["table"])
    block = next(b for b in blocks if b.id == target["passage"])
    _article_body(block, blocks)
    start = max((q["end"] for q in rule["qualifiers"] if q["kind"] == "condition"), default=_body_start(block))
    raw = block.text[start:target["end"]]
    clause = raw.lstrip("、，, \t　\n\r")
    verb, _ = _FORMS[rule["action"]["kind"]]
    phrase = pdf_layout_fold(clause.strip()).removesuffix("。").removesuffix(verb)
    pattern = _DELEGATED if rule["action"].get("requires_authority") else _SCOPED_PARTICIPANTS
    match = pattern.fullmatch(phrase)
    if match is None:
        raise ValueError("Unsupported participant wording in a scoped approval action")
    constraints = {key: value for key, value in match.groupdict().items() if value}
    if constraints:
        # Store offsets into the inspected record. No source quotes enter navigation results.
        constraints["start"] = block.start + start + len(raw) - len(clause)
        constraints["end"] = block.start + target["end"]
    return constraints
