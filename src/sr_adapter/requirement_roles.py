"""Read an object in a declared relationship role without a reference answer.

The caller declares two disjoint endpoint roles of the second predicate.
The result is a candidate in this evidence set, never permission to act.
"""
from collections import defaultdict

from .recovery_plans import _id
from .requirement_archive import read_requirement_archive


def lookup_requirement_role(path, *, expected_id, run_id, document, subject, predicate,
                            via_document, via_predicate, role):
    """Trace S-P-? to either endpoint of a second relation in the same run and layer.

    Require positive evidence for the role of *every* observed candidate.
    A missing or conflicting witness never eliminates a competing reading.
    Return the compact claim and unit keys needed to inspect both hops.
    """
    if not expected_id:
        raise ValueError("Pin the requirement archive")
    archive = read_requirement_archive(path, expected_id=expected_id)
    return _lookup(archive, run_id, document, subject, predicate, via_document, via_predicate, role)


def _lookup(archive, run_id, document, subject, predicate, via_document, via_predicate, role):
    if _id(run_id) not in archive["runs"]:
        raise ValueError("Unknown extraction run")
    spec = archive["runs"][run_id]["spec"]
    checked = archive["checked"][run_id]
    docs = {d["name"]: d for d in spec["documents"]}
    if (type(document) is not str or type(via_document) is not str or document not in docs or via_document not in docs
            or docs[document]["layer"] != docs[via_document]["layer"]):
        raise ValueError("Choose two named sources in the same evidence layer")
    if (_id(subject) not in spec["terms"] or _id(predicate) not in spec["relations"]
            or _id(via_predicate) not in spec["relations"] or via_predicate == predicate
            or role not in ("subject", "object")):
        raise ValueError("Use a known subject, distinct predicates and a subject or object role")
    units = checked["units"]
    values = defaultdict(list)
    claims = {}
    for row in checked["claims"]:
        if (units[row["unit"]]["document"] == document and row["s"] == subject and row["p"] == predicate):
            values[row["o"]].append(row["claim"])
            claims[row["claim"]] = row
    witnesses = {value: {"subject": [], "object": []} for value in values}
    for row in checked["claims"]:
        if units[row["unit"]]["document"] != via_document or row["p"] != via_predicate:
            continue
        for key, part in (("s", "subject"), ("o", "object")):
            if row[key] in witnesses:
                witnesses[row[key]][part].append(row["claim"])
                claims[row["claim"]] = row
    matches, untyped, conflicts, candidates = [], [], [], []
    for value in sorted(values):
        links = witnesses[value]
        roles = [k for k, ids in links.items() if ids]
        if not roles:
            untyped.append(value)
        elif len(roles) > 1:
            conflicts.append(value)
        elif role in roles:
            matches.append(value)
        candidates.append({"value": value, "label": spec["terms"][value], "claims": values[value],
                           "roles": roles, "witnesses": links})
    if checked["issues"]:
        status = "needs_review"
    elif conflicts or untyped:
        status = "uncertain_role"
    elif not matches:
        status = "no_match"
    else:
        status = "unique" if len(matches) == 1 else "multiple"
    # Keep every passage once even when many assertions share the same text.
    evidence = {}
    for uid in sorted({row["unit"] for row in claims.values()}):
        unit = units[uid]
        evidence[uid] = {**unit, "source_sha256": docs[unit["document"]]["sha256"]}
    return {
        "archive_id": archive["archive_id"], "run_id": run_id, "request_id": checked["request_id"],
        "query": dict(document=document, subject=subject, predicate=predicate,
                      via_document=via_document, via_predicate=via_predicate, role=role),
        "role_status": status, "value": matches[0] if status == "unique" else None,
        "semantic_review": checked["semantic_review"], "issues": checked["issues"], "gaps": checked["gaps"],
        "matches": matches, "untyped": untyped, "conflicts": conflicts, "candidates": candidates,
        "claims": [{k: v for k, v in row.items() if k != "quote"} for _, row in sorted(claims.items())],
        "units": evidence,
    }
