"""Immutable, host-declared history for a single simulated approval.

A history is a complete ordered scenario, not an external event log. Replay
reuses the verified source actions, including their guards, on every read.
"""
from datetime import datetime, timedelta, timezone
import json
import re

from .knowledge import sha256
from .local_ontology import _evaluate_inspection, _snapshot
from .route_transitions import edge_state
from .tables import canonical_json

_SQL = ("CREATE TABLE sro_approval_histories (history_id TEXT PRIMARY KEY NOT NULL, "
        "collection TEXT NOT NULL, policy_id TEXT NOT NULL, declaration BLOB NOT NULL)")
_MAX_BYTES = 1024 * 1024
_MAX_EVENTS = 256
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                        r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])")


def instant(value):
    """Require an explicit, known offset. Reject precision that datetime would truncate."""
    if type(value) is not str or not _TIMESTAMP.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Use a timestamp with seconds and Z or a known UTC offset")
    try:
        timestamp = value.replace("Z", "+00:00")
        if "." in timestamp:
            # Python 3.10 accepts only three or six fractional digits.
            timestamp = timestamp[:20] + timestamp[20:-6].ljust(6, "0") + timestamp[-6:]
        return datetime.fromisoformat(timestamp).astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid or out-of-range approval timestamp") from exc


def _utc(value):
    return value.isoformat().replace("+00:00", "Z")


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
    normalized = []
    previous = None
    for item in events:
        if (type(item) is not dict or set(item) != {"at", "edge_id", "facts"}
                or type(item["edge_id"]) is not str or item["edge_id"] not in policy["source_actions"]
                or type(item["facts"]) is not dict
                or any(type(k) is not str or (v is not None and type(v) is not bool)
                       for k, v in item["facts"].items())):
            raise ValueError("Each event requires at, a bound action edge_id and boolean or null facts")
        at = instant(item["at"])
        if previous is not None and at <= previous:
            raise ValueError("Use strictly increasing approval event times")
        normalized.append({**item, "at": _utc(at)})
        previous = at
    data = canonical_json({"profile": "ontology_approval_history/1", "collection": policy["collection"],
                           "policy_id": policy["policy_id"], "events": normalized})
    if len(data) > _MAX_BYTES:
        raise ValueError("Approval history exceeds 1 MiB")
    return data


def _replay(policy, rules, events, cutoff):
    validity = policy["validity"]
    approved, explicit = validity["action_fact"], validity["explicit_fact"]
    bindings = {b["edge_id"]: b for b in policy["bindings"]}
    indices = {canonical_json(rule["reference"]): i for i, rule in enumerate(policy["rules"])}
    trail = []
    status, origin, deadline = "empty", None, None

    def advance(at):
        nonlocal status, origin
        if deadline is not None and at >= deadline:
            status, origin = "expired", None
        return {approved: status == "active", explicit: origin == "execution"}

    def snapshot():
        facts = advance(cutoff)
        return {"status": status, "origin": origin, "expires_at": _utc(deadline) if deadline else None,
                "events": trail.copy()}, facts

    prefix = None
    for event in events:
        at = instant(event["at"])
        # Validate even a copied declaration's future suffix. Expose only
        # the prefix and never backfill its facts from a later event.
        if cutoff is not None and at > cutoff and prefix is None:
            prefix = snapshot()
        before = advance(at)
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
                      "after": advance(at), "expires_at": _utc(deadline) if deadline else None})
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


def read_history(connection, policy, rules, history_id, as_of):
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
    replay, effective = _replay(policy, rules, declaration["events"], cutoff)
    return {"history_id": history_id, "as_of": _utc(cutoff), **replay}, effective
