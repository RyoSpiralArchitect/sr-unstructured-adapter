"""Compare directed, scoped evidence with a separate human reference."""
from collections import Counter, defaultdict

from .recovery_plans import _id
from .recovery_requirements import _bounded, _copy, _roles_match, _structured


def checked_rubric(run, checked, items):
    """Reject impossible, duplicated and out-of-scope expectations before scoring."""
    items = _copy(items, 2 * 1024 * 1024)
    if type(items) is not list or len(items) > 2048:
        raise ValueError("Supply a list of up to 2048 expected statements")
    bindings = _structured(run["spec"], checked["units"])
    known = set()
    for item in items:
        if type(item) is not dict or set(item) != {"s", "p", "o", "units", "cues"}:
            raise ValueError("Expected a triple with units and cues")
        s, p, o = map(_id, key(item))
        if (s not in run["spec"]["terms"] or o not in run["spec"]["terms"]
                or p not in run["spec"]["relations"] or (s, p, o) in known):
            raise ValueError("Unknown or duplicate reference triple")
        known.add((s, p, o))
        units, cues = item["units"], item["cues"]
        for values in (units, cues):
            if (type(values) is not list or not 1 <= len(values) <= 128
                    or len({_bounded(v, 16384, "reference value") for v in values}) != len(values)):
                raise ValueError("Require distinct allowed units and literal cues")
        for unit in units:
            if unit not in checked["units"] or any(c not in checked["units"][unit]["text"] for c in cues):
                raise ValueError("Expected cues must occur in each allowed source unit")
            if not _roles_match(bindings, unit, item):
                raise ValueError("Expected statement conflicts with a locator role")
    return items


def key(row):
    return row["s"], row["p"], row["o"]


def compare(checked, rubric):
    """One count per directed triple in a single revision. No fuzzy repair."""
    rows, matched, missed = checked["claims"], {}, []
    by_edge = defaultdict(list)
    for row in rows:
        by_edge[key(row)].append(row)
    for item in rubric:
        predicted = by_edge[key(item)]
        in_scope = [r for r in predicted if r["unit"] in item["units"]]
        supported = [r for r in in_scope if all(needle in r["quote"] for needle in item["cues"])]
        if not supported:
            reason = "short_quote" if in_scope else "wrong_unit" if predicted else "missing"
            missed.append({"triple": list(key(item)), "reason": reason})
        else:
            matched[" ".join(key(item))] = [r["claim"] for r in supported]
    expected = {key(item): item for item in rubric}
    extra = sorted({key(r) for r in rows} - expected.keys())
    wrong_units = [r["claim"] for r in rows if key(r) in expected and r["unit"] not in expected[key(r)]["units"]]
    reasons = Counter(m["reason"] for m in missed)
    return {"expected": len(expected), "proposed": len(rows) + len(checked["issues"]),
            "anchored": len(rows), "unique": len({key(r) for r in rows}), "strict": len(matched),
            "scoped": len(matched) + reasons["short_quote"], "semantic_edges": len(expected)-reasons["missing"],
            "matched": matched, "missed": missed, "unlisted": [list(k) for k in extra],
            "wrong_unit_claims": wrong_units, "issues": checked["issues"], "gap_count": len(checked["gaps"])}
