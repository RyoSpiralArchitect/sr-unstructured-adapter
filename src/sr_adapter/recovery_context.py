"""Compact model inputs from verified searches. No dynamic SQL or free-form policy."""
from .knowledge import sha256
from .recovery_plans import _count, _id, verify_recovery
from .tables import canonical_json

_MINUTE = 60_000_000


def _reference(scope_id, name, search_id):
    if (type(scope_id) is not str or len(scope_id) != 64
            or any(c not in "0123456789abcdef" for c in scope_id)):
        raise ValueError("Bind the request to a pinned archive or proof digest")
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
