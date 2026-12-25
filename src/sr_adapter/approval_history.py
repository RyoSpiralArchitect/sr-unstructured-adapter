"""Immutable, host-declared histories of simulated approvals.

A history is a complete ordered scenario, not an external event log. Replay
reuses the verified source actions, including their guards, on every read.
"""
from collections import defaultdict
from datetime import timedelta
import json

from .approval_authority import check_signer, scope_key, validate_signer
from .approval_time import instant, utc
from .knowledge import sha256
from .local_ontology import _evaluate_inspection, _snapshot
from .route_transitions import edge_state
from .tables import canonical_json

_SQL = ("CREATE TABLE sro_approval_histories (history_id TEXT PRIMARY KEY NOT NULL, "
        "collection TEXT NOT NULL, policy_id TEXT NOT NULL, declaration BLOB NOT NULL)")
_MAX_BYTES = 1024 * 1024
_MAX_EVENTS = 256


def _schema(connection, *, create=False):
    row = connection.execute("SELECT sql FROM sqlite_master WHERE name='sro_approval_histories'").fetchone()
    if row is None and create:
        connection.execute(_SQL)
    elif row != (_SQL,):
        raise ValueError("Missing or incompatible approval history catalog")


def _declaration(policy, events):
    if "validity" not in policy:
        raise ValueError("Only timed approval policies support a history")
    if type(events) is not list or len(events) > _MAX_EVENTS:
        raise ValueError(f"Supply an ordered list of up to {_MAX_EVENTS} events")
    scoped = "authority" in policy
    fields = {"at", "edge_id", "facts"}
    if scoped:
        fields.update(("scope", "signer"))
    normalized = []
    previous = {}
    for item in events:
        if (type(item) is not dict or set(item) != fields
                or type(item["edge_id"]) is not str or item["edge_id"] not in policy["source_actions"]
                or type(item["facts"]) is not dict
                or any(type(k) is not str or (v is not None and type(v) is not bool)
                       for k, v in item["facts"].items())):
            raise ValueError("Each event requires at, a bound action edge_id and boolean or null facts")
        key = scope_key(item["scope"]) if scoped else None
        if scoped:
            validate_signer(item["signer"])
        at = instant(item["at"])
        if key in previous and at <= previous[key]:
            raise ValueError("Use strictly increasing event times within each approval scope")
        normalized.append({**item, "at": utc(at)})
        previous[key] = at
    if scoped:
        # Simultaneous independent events have no order across different scopes.
        normalized.sort(key=lambda event: scope_key(event["scope"]))
    profile = "ontology_approval_history/2" if scoped else "ontology_approval_history/1"
    data = canonical_json({"profile": profile, "collection": policy["collection"],
                           "policy_id": policy["policy_id"], "events": normalized})
    if len(data) > _MAX_BYTES:
        raise ValueError("Approval history exceeds 1 MiB")
    return data


def _replay(policy, rules, events, cutoff, selected=None):
    bindings = {b["edge_id"]: b for b in policy["bindings"]}
    indices = {canonical_json(rule["reference"]): i for i, rule in enumerate(policy["rules"])}
    groups = defaultdict(list)
    for event in events:
        groups[scope_key(event["scope"]) if "scope" in event else None].append(event)
    key = scope_key(selected) if selected is not None else None
    groups.setdefault(key, [])
    # Revalidate the entire declaration, including scopes not projected.
    states = {k: _timeline(policy, rules, bindings, indices, group, cutoff) for k, group in groups.items()}
    if cutoff is not None:
        replay, effective = states.pop(key)
        return replay, effective, {k: v[0] for k, v in states.items() if v[0]["events"]}


def _timeline(policy, rules, bindings, indices, events, cutoff):
    validity = policy["validity"]
    approved, explicit = validity["action_fact"], validity["explicit_fact"]
    grants = policy.get("authority_graph", {}).get("grants")
    trail = []
    status, origin, deadline, latest = "empty", None, None, None

    def state_at(at):
        state = status
        proof = {}
        if latest is not None and grants is not None:
            event = trail[latest]
            decision = policy["source_actions"][event["edge_id"]]
            current = check_signer(grants, event["scope"], event["signer"], decision, at)
            proof = {"decision_index": latest, "authority_at_query": current}
            # A valid cancellation is final even when the canceller later
            # loses authority. Only a positive decision can lapse.
            if state == "active" and policy["authority"]["dependency"] == "continuous" and not current["allowed"]:
                state = "authority_lapsed"
        if deadline is not None and at >= deadline:
            state = "expired"
        active = state == "active"
        facts = {approved: active, explicit: active and origin == "execution"}
        return {"status": state, "origin": origin if active else None,
                "expires_at": utc(deadline) if deadline else None, **proof}, facts

    def snapshot():
        audit, facts = state_at(cutoff)
        return {**audit, "events": trail.copy()}, facts

    prefix = None
    for event in events:
        at = instant(event["at"])
        # Validate even a copied declaration's future suffix. Expose only
        # the prefix and never backfill its facts from a later event.
        if cutoff is not None and at > cutoff and prefix is None:
            prefix = snapshot()
        _, before = state_at(at)
        edge, inputs = event["edge_id"], event["facts"]
        binding = bindings[edge]
        if inputs.keys() - (set(binding["facts"].values()) - before.keys()):
            raise ValueError("Use only this action's external guard facts")
        index = indices[canonical_json(binding["rule"])]
        facts = inputs | before
        values = {key: facts.get(alias) for key, alias in binding["facts"].items()}
        assessment = _evaluate_inspection(rules[index], values)
        action = policy["source_actions"][edge]
        kind = action["action_kind"]
        state, reason = edge_state(policy["rules"][index], assessment, kind)
        if state != "open":
            raise ValueError(f"History action guard did not pass: {reason}")
        if grants is not None:
            check = check_signer(grants, event["scope"], event["signer"], action, at)
            if not check["allowed"]:
                raise ValueError("History authority check failed: " + check["reason"])
            # Expose just the inputs used by this event's article. Current
            # scenario values must never be backfilled into a past decision.
            guard = {"reason": reason, "facts": {alias: facts.get(alias) for alias in binding["facts"].values()},
                     "derived": sorted(set(binding["facts"].values()) & before.keys())}
            event = {**event, "authority_at_event": check, "guard_at_event": guard}
        if kind in ("execution", "deemed"):
            status, origin = "active", kind
            try:
                deadline = at + timedelta(days=validity["days"])
            except OverflowError as exc:
                raise ValueError("Approval expiry outside supported timestamp range") from exc
        elif kind == "revocation":
            status, origin, deadline = "revoked", None, None
        # A permission never grants approval or renews an existing deadline.
        trail.append({**event, "rule_index": index, "action_kind": kind, "before": before,
                      "expires_at": utc(deadline) if deadline else None})
        if kind != "permission":
            latest = len(trail) - 1
        _, trail[-1]["after"] = state_at(at)
    if cutoff is not None:
        return prefix or snapshot()


def store_history(connection, policy, rules, events):
    data = _declaration(policy, events)
    history_id = sha256(data)
    _replay(policy, rules, json.loads(data)["events"], None)
    _schema(connection, create=True)
    inserted = connection.execute(
        "INSERT INTO sro_approval_histories VALUES (?, ?, ?, ?) ON CONFLICT(history_id) DO NOTHING",
        (history_id, policy["collection"], policy["policy_id"], data),
    ).rowcount
    if _load(connection, policy, history_id) != data:
        raise ValueError("Modified approval history")
    return {"status": "committed", "collection": policy["collection"], "policy_id": policy["policy_id"],
            "history_id": history_id, "inserted": bool(inserted), "event_count": len(events)}


def _load(connection, policy, history_id):
    row = connection.execute(
        "SELECT declaration FROM sro_approval_histories WHERE history_id=? AND collection=? AND policy_id=? "
        "AND typeof(declaration)='blob' AND length(declaration)<=?",
        (history_id, policy["collection"], policy["policy_id"], _MAX_BYTES),
    ).fetchone()
    if row is None or sha256(row[0]) != history_id:
        raise ValueError("Unknown or modified approval history")
    return row[0]


def read_history(connection, policy, rules, history_id, as_of, selected=None):
    _snapshot(history_id)
    cutoff = instant(as_of)
    _schema(connection)
    data = _load(connection, policy, history_id)
    try:
        declaration = json.loads(data)
    except RecursionError as exc:
        raise ValueError("Invalid approval history") from exc
    if type(declaration) is not dict or _declaration(policy, declaration.get("events")) != data:
        raise ValueError("Invalid approval history scope")
    replay, effective, others = _replay(policy, rules, declaration["events"], cutoff, selected)
    if selected is not None:
        replay["scope"] = selected
    return {"history_id": history_id, "as_of": utc(cutoff), **replay}, effective, others
