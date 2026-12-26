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


def near_misses(checked, rubric, score):
    """Flag one-field differences inside the allowed units. Never award credit."""
    missed = {tuple(m["triple"]) for m in score["missed"]}
    by_unit = defaultdict(list)
    for claim in checked["claims"]:
        by_unit[claim["unit"]].append(claim)
    for no, ref in enumerate(rubric, 1):
        expected = key(ref)
        if expected not in missed:
            continue
        for uid in ref["units"]:
            for claim in by_unit[uid]:
                actual = key(claim)
                fields = [k for k, v, w in zip(("subject", "predicate", "object"), expected, actual) if v != w]
                if len(fields) == 1:
                    change = fields[0]
                elif actual != expected and actual == expected[::-1]:
                    change = "direction"
                else:
                    continue
                yield no, claim["claim"], change


def review_requirement_run(database, *, expected_id, run_id, rubric, offset=0, limit=20):
    """Review a run against manually supplied expectations, without contacting a provider."""
    from .requirement_archive import read_requirement_archive

    if not expected_id or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Supply a pinned requirement archive and a range of 1..100 rows")
    archive = read_requirement_archive(database, expected_id=expected_id)
    if _id(run_id) not in archive["runs"]:
        raise ValueError("Unknown requirement run")
    run, checked = archive["runs"][run_id], archive["checked"][run_id]
    rubric = checked_rubric(run, checked, rubric)
    score = compare(checked, rubric)
    index = {c["claim"]: c for c in checked["claims"]}
    differences, total = [], 0
    for no, claim, field in near_misses(checked, rubric, score):
        total += 1
        if total <= offset or total > offset + limit:
            continue
        row = index[claim]
        differences.append({"reference_no": no, "expected": rubric[no-1], "observed": row,
                            "field": field, "evidence": checked["units"][row["unit"]]})
    return {"run_id": run_id, "archive_id": expected_id, "score": score,
            "difference_count": total, "near_misses": differences}
