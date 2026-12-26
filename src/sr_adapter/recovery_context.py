"""Compact model inputs from verified searches. No dynamic SQL or free-form policy."""
from collections import Counter

from .knowledge import sha256
from .recovery_plans import _count, _id, _ids, verify_recovery
from .tables import canonical_json

_MINUTE = 60_000_000


def _validate_scope(scope_id):
    if (type(scope_id) is not str or len(scope_id) != 64
            or any(c not in "0123456789abcdef" for c in scope_id)):
        raise ValueError("Bind the request to a pinned archive or proof digest")


def _reference(scope_id, name, search_id):
    _validate_scope(scope_id)
    return sha256(canonical_json(["recovery_context/1", scope_id, _id(name), search_id]))


def pack_recovery_context(searches, *, scope_id, max_plans=16, max_bytes=131072):
    """Return a bounded table for a model, excluding trial notes and source text.

    Names are host-assigned. Bind each search to a pinned scope. Verify
    source policy and estimates before supplying these computed results.
    """
    _count(max_plans, 64, positive=True)
    _count(max_bytes, 8 * 1024 * 1024, positive=True)
    if type(searches) is not dict or not 1 <= len(searches) <= 32:
        raise ValueError("Name 1..32 recovery searches")
    keys = sorted(_id(k) for k in searches)
    verified = {k: verify_recovery(searches[k]) for k in keys}
    whole = all(p["cost"]["elapsed_us"] % _MINUTE == 0 for s in verified.values() for p in s["frontier"])
    divisor, elapsed = (_MINUTE, "elapsed_minutes") if whole else (1, "elapsed_us")
    cases = {}
    for key, s in verified.items():
        rows = s["frontier"]
        cases[key] = {
            "reference": _reference(scope_id, key, s["search_id"]), "status": s["status"],
            "minimum_changes": s["minimum_changes"],
            "frontier_count": len(rows), "truncated": len(rows) > max_plans,
            "frontier": [[p["changes"], p["cost"]["changes"], p["cost"]["elapsed_us"] // divisor,
                          p["cost"]["peak_minutes"], p["cost"]["impact_count"]] for p in rows[:max_plans]],
        }
    result = {
        "profile": "recovery_context/1", "simulation_only": True,
        "columns": ["action_ids", "changes", elapsed, "peak_minutes", "impact_count"],
        "guidance": (
            "Only minimum certifies a frontier. No solution is scoped to the supplied choices. "
            "Undetermined and limited withhold conclusions. Disclose truncated lists. "
            "Elapsed time includes waiting, peak is the highest total assigned to one actor, "
            "impact counts distinct potential targets. Absent optional caps impose no extra limit. "
            "These are computed simulations. Never present them as policy text or real authority."
        ),
        "cases": cases,
    }
    if len(canonical_json(result)) > max_bytes:
        raise ValueError("Recovery context exceeds the byte budget")
    return result


def resolve_recovery_selection(search, *, scope_id, case_id, reference, changes, reported_cost=None):
    """Resolve a model's suggestion to the full, certified plan in the given search.

    The caller supplies the original search. Costs and signer information
    are always read back from it. This never performs an action.
    """
    checked = verify_recovery(search)
    if type(reference) is not str or _reference(scope_id, case_id, checked["search_id"]) != reference:
        raise ValueError("Different recovery search")
    if checked["status"] != "minimum":
        raise ValueError("No certified recovery plan")
    if (type(changes) is not list or len(changes) > len(checked["schedule"])
            or any(type(k) is not str for k in changes) or len(set(changes)) != len(changes)):
        raise ValueError("Choose a list of distinct action IDs")
    ids = set(changes)
    for row in checked["frontier"]:
        if set(row["changes"]) == ids:
            if reported_cost is not None and canonical_json(reported_cost) != canonical_json(row["cost"]):
                raise ValueError("Reported costs do not match the verified plan")
            return {"case_id": case_id, "scope_id": scope_id, "search_id": checked["search_id"],
                    "simulation_only": True, "plan": row,
                    "offers": [dict(checked["schedule"][k], id=k) for k in row["changes"]]}
    raise ValueError("Selection is outside the certified frontier")


def check_recovery_citations(searches, *, scope_id, source_ids, citations,
                             required_sources=None, required_cases=None):
    """Check exact citation membership in one host-defined batch.

    Only citations come from the model. Use the original searches, pin and
    source IDs exposed by the host. Supply an empty mapping if the model
    received no computed references. This checks a flat citation list, not
    which passage supports each statement. Never repair a partial ID.
    """
    _validate_scope(scope_id)
    if type(searches) is not dict or len(searches) > 32:
        raise ValueError("Name at most 32 recovery searches")
    sources = set(_ids(source_ids, subject="source"))
    expected_sources = set(_ids([] if required_sources is None else required_sources, subject="source"))
    expected_cases = set(_ids([] if required_cases is None else required_cases, subject="case"))
    if expected_sources - sources or expected_cases - searches.keys():
        raise ValueError("Require only IDs included in the host batch")
    if (type(citations) is not list or len(citations) > 512
            or any(type(k) is not str or not 1 <= len(k) <= 256 for k in citations)):
        raise ValueError("Citations must be a list of up to 512 short strings")
    refs = {}
    for name in sorted(_id(k) for k in searches):
        ref = _reference(scope_id, name, verify_recovery(searches[name])["search_id"])
        if ref in sources or ref in refs:
            raise ValueError("Ambiguous recovery citation")
        refs[ref] = name
    counts = Counter(citations)
    matched = {name: ref for ref, name in refs.items() if ref in counts}
    problems = {
        "unknown": sorted(counts.keys() - sources - refs.keys()),
        "duplicates": sorted(k for k, v in counts.items() if v > 1),
        "missing_sources": sorted(expected_sources - counts.keys()),
        "missing_cases": sorted(expected_cases - matched.keys()),
    }
    status = "review" if any(problems.values()) else ("matched" if citations else "not_reported")
    return {"scope_id": scope_id, "status": status, "source_ids": sorted(sources & counts.keys()),
            "case_references": matched, **problems}


def _resolve_field(source, path, operation):
    """Follow literal paths through a selected evidence record. Never interpret SQL."""
    if type(path) is not list or not 1 <= len(path) <= 16:
        raise ValueError("Use 1..16 literal path components")
    value = source
    for key in path:
        if type(key) is str and 0 < len(key) <= 128:
            value = value.get(key) if type(value) is dict else None
        elif type(key) is int and 0 <= key <= 65535:
            value = value[key] if type(value) is list and key < len(value) else None
        else:
            raise ValueError("Use object keys or nonnegative array indexes")
    if operation == "count":
        return len(value) if type(value) is list else None
    if operation != "value":
        raise ValueError("Choose value or count")
    if type(value) in (int, str, bool) and len(canonical_json(value)) <= 1024:
        return value
    if (type(value) is list and len(value) <= 64 and all(type(v) in (int, str, bool) for v in value)
            and len(canonical_json(value)) <= 4096):
        return value
    return None


def check_recovery_facts(path, *, archive_id, case_id, fields, reported):
    """Compare reported claims with the host's named fields in a pinned archive.

    Only reported is model supplied. Keep source identity, case and path
    selection host-controlled. Array counts count entries, including repeats.
    Missing evidence cannot establish zero. This does not verify a source's
    truth, interpret free text or authenticate the supplied archive ID.
    """
    from .recovery_archive import read_recovery_archive

    if type(fields) is not dict or not 1 <= len(fields) <= 32 or type(reported) is not dict:
        raise ValueError("Supply 1..32 field specifications and a report")
    names = sorted(_id(k) for k in fields)
    if len(reported) > 32 or reported.keys() - fields.keys():
        raise ValueError("Unrequested fact in the model report")
    for value in reported.values():
        if value is not None and _resolve_field([value], [0], "value") is None:
            raise ValueError("Expected small scalar facts or lists of scalar IDs")
    if type(archive_id) is not str or not archive_id:
        raise ValueError("Supply a pinned archive ID")
    store = read_recovery_archive(path, expected_id=archive_id)
    if _id(case_id) not in store["cases"]:
        raise ValueError("Unknown case")
    available = store["cases"][case_id]["evidence"]
    details = {}
    for name in names:
        spec = fields[name]
        if type(spec) is not dict or set(spec) != {"evidence_id", "path", "operation"}:
            raise ValueError("Each requested fact needs evidence_id, path and operation")
        key = _id(spec["evidence_id"])
        if key not in available:
            raise ValueError("Evidence is outside the selected case")
        expected = _resolve_field(store["evidence"][key], spec["path"], spec["operation"])
        claim = reported.get(name)
        if expected is None:
            status = "unavailable"
        elif name not in reported:
            status = "not_reported"
        elif type(claim) is type(expected) and canonical_json(claim) == canonical_json(expected):
            status = "matched"
        else:
            status = "mismatch"
        # Paths and reported lists contain only validated scalar values.
        # A caller may reuse both containers for the next case.
        details[name] = {**spec, "path": spec["path"].copy(), "expected": expected,
                         "reported": claim.copy() if type(claim) is list else claim, "status": status}
    return {"archive_id": archive_id, "case_id": case_id, "fields": details,
            "status": "matched" if all(d["status"] == "matched" for d in details.values()) else "review"}
