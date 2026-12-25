"""Immutable, host-declared histories of simulated approvals.

A history is a complete ordered scenario, not an external event log. Replay
reuses the verified source actions, including their guards, on every read.
"""
from collections import defaultdict
from datetime import timedelta
import json

from .approval_authority import approval_order, check_signer, scope_key, validate_signer
from .approval_time import instant, utc
from .grant_approvals import GrantApprovals, decision_status
from .knowledge import sha256
from .local_ontology import _evaluate_inspection, _snapshot
from .route_transitions import edge_state
from .tables import canonical_json

_SQL = ("CREATE TABLE sro_approval_histories (history_id TEXT PRIMARY KEY NOT NULL, "
        "collection TEXT NOT NULL, policy_id TEXT NOT NULL, declaration BLOB NOT NULL)")
_MAX_BYTES = 1024 * 1024
_MAX_EVENTS = 256
SCOPED_EVENT_FIELDS = ("at", "edge_id", "scope", "signer", "facts")


class RejectedAction(ValueError):
    """A structurally valid trial history failed an action guard or a signer check."""

    def __init__(self, message, reason, event):
        super().__init__(message + reason)
        self.reason = reason
        self.event = event


class HistoryLimit(ValueError):
    """A proposed sequence exceeds the supported declaration size."""


def _schema(connection, *, create=False):
    row = connection.execute("SELECT sql FROM sqlite_master WHERE name='sro_approval_histories'").fetchone()
    if row is None and create:
        connection.execute(_SQL)
    elif row != (_SQL,):
        raise ValueError("Missing or incompatible approval history catalog")


def validate_event(item, *, scoped, actions=None):
    """Check the same event shape at configuration and at policy binding."""
    fields = set(SCOPED_EVENT_FIELDS) if scoped else {"at", "edge_id", "facts"}
    if (type(item) is not dict or set(item) != fields or type(item["edge_id"]) is not str
            or (actions is not None and item["edge_id"] not in actions)
            or type(item["facts"]) is not dict
            or any(type(k) is not str or (v is not None and type(v) is not bool)
                   for k, v in item["facts"].items())):
        raise ValueError("Each event requires at, a bound action edge_id and boolean or null facts")
    key = scope_key(item["scope"]) if scoped else None
    if scoped:
        validate_signer(item["signer"])
    return key, instant(item["at"])


def _declaration(policy, events):
    if "validity" not in policy:
        raise ValueError("Only timed approval policies support a history")
    if type(events) is not list or len(events) > _MAX_EVENTS:
        raise HistoryLimit(f"Supply an ordered list of up to {_MAX_EVENTS} events")
    scoped = "authority" in policy
    normalized = []
    previous = {}
    for item in events:
        key, at = validate_event(item, scoped=scoped, actions=policy["source_actions"])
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
        raise HistoryLimit("Approval history exceeds 1 MiB")
    return data


def _replay(policy, rules, events, cutoff, selected=None):
    bindings = {b["edge_id"]: b for b in policy["bindings"]}
    indices = {canonical_json(rule["reference"]): i for i, rule in enumerate(policy["rules"])}
    groups = defaultdict(list)
    for event in events:
        groups[scope_key(event["scope"]) if "scope" in event else None].append(event)
    key = scope_key(selected) if selected is not None else None
    groups.setdefault(key, [])
    # Authorize the grant approvals first, including empty scopes. A later
    # consumer can then inspect its prerequisites at any earlier instant.
    approvals = None
    order = []
    if policy.get("authority", {}).get("grant_approvals"):
        approvals = GrantApprovals(policy)
        order = approval_order(approvals.grants)
    # Revalidate the entire declaration, including scopes not projected.
    states = {}
    for k in dict.fromkeys([*order, *groups]):
        states[k], trail = _timeline(policy, rules, bindings, indices, groups[k], cutoff, approvals)
        if approvals is not None:
            approvals.register(k, trail)
    if cutoff is not None:
        replay, effective = states.pop(key)
        return replay, effective, {k: v[0] for k, v in states.items() if v[0]["events"]}, approvals


def _timeline(policy, rules, bindings, indices, events, cutoff, approvals):
    validity = policy["validity"]
    approved, explicit = validity["action_fact"], validity["explicit_fact"]
    grants = policy.get("authority_graph", {}).get("grants")
    trail = []
    dependency = policy.get("authority", {}).get("dependency")
    deadline, latest = None, None

    def state_at(at):
        state, origin, current = "empty", None, None
        proof = {}
        if latest is not None:
            event = trail[latest]
            if grants is not None:
                decision = policy["source_actions"][event["edge_id"]]
                current = check_signer(grants, event["scope"], event["signer"], decision, at, approvals)
                proof = {"decision_index": latest, "authority_at_query": current}
            state = decision_status(event, at, dependency, current)
            origin = event["action_kind"]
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
            raise RejectedAction("History action guard did not pass: ", reason, event)
        if grants is not None:
            check = check_signer(grants, event["scope"], event["signer"], action, at, approvals)
            if not check["allowed"]:
                raise RejectedAction("History authority check failed: ", check["reason"], event)
            # Expose just the inputs used by this event's article. Current
            # scenario values must never be backfilled into a past decision.
            guard = {"reason": reason, "facts": {alias: facts.get(alias) for alias in binding["facts"].values()},
                     "derived": sorted(set(binding["facts"].values()) & before.keys())}
            event = {**event, "authority_at_event": check, "guard_at_event": guard}
        if kind in ("execution", "deemed"):
            try:
                deadline = at + timedelta(days=validity["days"])
            except OverflowError as exc:
                raise ValueError("Approval expiry outside supported timestamp range") from exc
        elif kind == "revocation":
            deadline = None
        # A permission never grants approval or renews an existing deadline.
        trail.append({**event, "rule_index": index, "action_kind": kind, "before": before,
                      "expires_at": utc(deadline) if deadline else None})
        if kind != "permission":
            latest = len(trail) - 1
        _, trail[-1]["after"] = state_at(at)
    if cutoff is not None and prefix is None:
        prefix = snapshot()
    return prefix, trail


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


def read_history(connection, policy, rules, history_id, as_of, selected=None, *, require_complete=False):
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
    replay, effective, others, approvals = _replay(policy, rules, declaration["events"], cutoff, selected)
    if require_complete and any(instant(e["at"]) > cutoff for e in declaration["events"]):
        raise ValueError("Append scenarios require the entire recorded history at as_of")
    if selected is not None:
        replay["scope"] = selected
    return {"history_id": history_id, "as_of": utc(cutoff), **replay}, effective, others, approvals


def without_revocation(policy, rules, histories, as_of, grant_id, *, selected=None):
    """Replay the verified prefix at the same instant, omitting one cancellation.

    This is an in-memory counterfactual. Never edit the recorded history, reuse
    recorded before/after values, or assume later events are still admissible.
    """
    if type(grant_id) is not str or grant_id not in policy["authority_graph"]["grants"]:
        raise ValueError("Select an existing grant in a grant approval policy")
    grant = policy["authority_graph"]["grants"][grant_id]
    at = instant(as_of)
    if "approval_requirement" not in grant or at < instant(grant["starts_at"]):
        raise ValueError("Select a conditional grant at or after its start")
    subjects = {scope_key(t["scope"]) for t in grant["approval_requirement"]["terms"]}
    omitted, events = [], []
    for key, audit in histories.items():
        for event in audit["events"]:
            if key in subjects and event["at"] == as_of and event["action_kind"] == "revocation":
                omitted.append(event)
            else:
                events.append({k: event[k] for k in SCOPED_EVENT_FIELDS})
    if len(omitted) != 1:
        raise ValueError("Select the exact time of one grant approval revocation")
    try:
        control = _replay(policy, rules, events, at, selected)
    except ValueError as exc:
        raise ValueError("Removing this revocation invalidates another recorded event") from exc
    control[0]["as_of"] = as_of
    if selected is not None:
        control[0]["scope"] = selected
    return omitted[0], control
