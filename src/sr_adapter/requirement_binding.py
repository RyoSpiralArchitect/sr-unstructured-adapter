"""Bind a reviewed, closed work instruction to the existing recovery planner.

This boundary does not infer applicability, resources, time estimates or legal
authority. A caller selects a verified run, the accepted statements and active
guards. Required work is AND across needs and OR within each need's options.
"""
from collections import defaultdict

from .recovery_plans import _id, _ids, validate_planning
from .requirement_archive import read_requirement_archive

_OPERATIONS = {"requires", "option", "affects", "propagates", "protects"}


def _coverage(run, rows):
    """Check reachability in a closed instruction without inventing the missing edges."""
    if len({run["units"][r["unit"]]["document"] for r in rows}) > 1:
        raise ValueError("Check one work document at a time")
    needs, options, actions, impacts, sources = (defaultdict(list) for _ in range(5))
    edges = defaultdict(set)
    for row in rows:
        s, p, o, n = row["s"], row["p"], row["o"], row["claim"]
        if p == "requires":
            needs[o].append(n)
        elif p == "option":
            options[s].append(n)
            actions[o].append(n)
        elif p == "affects":
            impacts[s].append(n)
        elif p == "propagates":
            sources[s].append(n)
            edges[s].add(o)
    reachable = {r["o"] for r in rows if r["p"] == "affects" and r["s"] in actions}
    queue = list(reachable)
    while queue:
        for target in edges.get(queue.pop(), ()):
            if target not in reachable:
                reachable.add(target)
                queue.append(target)
    findings = []
    if not needs:
        findings.append({"reason": "no_required_work", "claims": []})
    for reason, linked, required in (
        ("need_without_option", needs, options),
        ("option_without_need", options, needs),
        ("action_without_impact", actions, impacts),
        ("impact_without_option", impacts, actions),
        ("unreachable_propagation", sources, reachable),
    ):
        for term in sorted(set(linked) - set(required)):
            findings.append({"reason": reason, "term": term, "claims": sorted(linked[term])})
    return {"coverage": "needs_review" if findings or run["issues"] else "connected", "findings": findings,
            "claims": sorted(row["claim"] for row in rows), "issues": run["issues"], "gaps": run["gaps"],
            "semantic_review": run["semantic_review"]}


def audit_requirement_work(database, *, expected_id, run_id, document=None):
    """Audit one self-contained operations document. Connectedness cannot prove completeness."""
    if not expected_id:
        raise ValueError("Pin the requirement archive")
    archive = read_requirement_archive(database, expected_id=expected_id)
    if _id(run_id) not in archive["runs"]:
        raise ValueError("Unknown extraction run")
    run = archive["checked"][run_id]
    names = {u["document"] for u in run["units"].values() if u["layer"] == "operations"}
    if document is None and len(names) == 1:
        document, = names
    if type(document) is not str or document not in names:
        raise ValueError("Select one named operations document")
    rows = [r for r in run["claims"] if run["units"][r["unit"]]["document"] == document and r["p"] in _OPERATIONS]
    return {"archive_id": expected_id, "run_id": run_id, "document": document, **_coverage(run, rows)}


def bind_requirement_work(database, *, expected_id, run_id, accepted, active_guards, offered, complete,
                          require_connected=False):
    """Return a coverage/impact projection with source references. Never execute a change.

    complete=True asserts that a reviewer has checked the completeness of
    this selected instruction, including impacts, offered options and guards.
    A missing option/seed still fails validation. An empty active list is an
    explicit caller decision, not a conclusion from the absence of claims.
    """
    if complete is not True or not expected_id or type(require_connected) is not bool:
        raise ValueError("Require the pinned archive and a reviewed complete work instruction")
    archive = read_requirement_archive(database, expected_id=expected_id)
    return _bind(archive["checked"], expected_id, run_id, accepted, active_guards, offered,
                 require_connected=require_connected)


def _bind(checked, expected_id, run_id, accepted, active_guards, offered, *, require_connected=False):
    if _id(run_id) not in checked:
        raise ValueError("Unknown extraction run")
    run = checked[run_id]
    by_id = {r["claim"]: r for r in run["claims"]}
    if (type(accepted) is not list or not accepted or any(type(n) is not int or n not in by_id for n in accepted)
            or len(set(accepted)) != len(accepted)):
        raise ValueError("Select distinct, anchored claim numbers")
    guards = _ids(active_guards, subject="guard")
    actions = _ids(offered, subject="action")
    if len(actions) > 32:
        raise ValueError("Offer at most 32 actions")
    index = defaultdict(set)
    edges = set()
    for n in accepted:
        row = by_id[n]
        s, p, o = row["s"], row["p"], row["o"]
        if run["units"][row["unit"]]["layer"] != "operations" or p not in _OPERATIONS:
            raise ValueError("Only accepted operation-layer work relations may be bound")
        index[s, p].add(o)
        if p == "propagates":
            edges.add((s, o))
    if require_connected and _coverage(run, [by_id[n] for n in accepted])["coverage"] != "connected":
        raise ValueError("Review disconnected or rejected work claims")
    if any(not index[g, "requires"] and not index[g, "protects"] for g in guards):
        raise ValueError("Unbound work guard")
    needs = sorted({need for g in guards for need in index[g, "requires"]})
    groups = {need: sorted(index[need, "option"].intersection(actions)) for need in needs}
    if any(not v for v in groups.values()):
        raise ValueError("No reviewed offer for a required task")
    seeds = {a: sorted(index[a, "affects"]) for a in actions}
    if any(not v for v in seeds.values()):
        raise ValueError("Missing direct impact for an offered action")
    effects = {a: sorted(s for (s, p), targets in index.items() if p == "option" and a in targets)
               for a in actions}
    protected = sorted({v for g in guards for v in index[g, "protects"]})
    planning = {"impact_edges": [list(pair) for pair in sorted(edges)]}
    if groups:
        planning["requires_any"] = [list(group) for group in sorted({tuple(v) for v in groups.values()})]
    if protected:
        planning["protected"] = protected
    return {
        **({"require_connected": True} if require_connected else {}),
        "archive_id": expected_id, "run_id": run_id, "accepted": sorted(accepted), "active_guards": guards,
        "required": needs, "alternatives": groups, "effects": effects, "affects": seeds,
        "planning": validate_planning(planning),
    }
