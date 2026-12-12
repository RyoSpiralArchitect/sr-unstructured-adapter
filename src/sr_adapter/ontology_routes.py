"""Content-addressed, host-declared links between diagram arrows and PDF rules.

Bindings pin both sources. Scenario facts are caller inputs and are never
written to the ontology. A successful walk is relative to this policy only.
"""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from .approval_actions import resolve_actions
from .diagram_traversal import guarded_diagram_route
from .grounded_rules import ACTION_AUTHOR, BOUNDARY_LOGIC_AUTHOR
from .knowledge import sha256
from .local_ontology import (
    MAX_BATCH_INSPECTIONS, _collection, _evaluate_inspection, _inspection_loader, _name, _reader,
    _receipt, _schema, _snapshot, inspect_ontology,
)
from .ontology_context import MAX_RAW_BYTES
from .ontology_graphs import inspect_ontology_graph
from .route_consistency import refine_route
from .route_transitions import edge_state, transition_route
from .rule_passages import passages, pdf_layout_fold
from .tables import canonical_json

_PROFILE = "ontology_route_policy/1"
_TRANSITIONS = "ontology_route_policy/2"
_SOURCE_ACTIONS = "ontology_route_policy/3"
_SQL = ("CREATE TABLE sro_route_policies (policy_id TEXT PRIMARY KEY NOT NULL, "
        "collection TEXT NOT NULL, declaration BLOB NOT NULL)")
_MAX_BYTES = 1024 * 1024
_GUIDANCE = (
    "Evaluate only this pinned host policy on the parsed arrows. Bindings and scenario inputs are caller "
    "declarations. Only route is traversable. A witness explains a blocked or unresolved alternative. "
    "An exclusion disables its own permission and never grants another one. A completion fixes shared "
    "unknowns for the whole walk and is hypothetical. Conflict details concern the rejected witness. "
    "No real-world authorization."
)
_STATE_GUIDANCE = (
    "Facts and top-level edges describe the initial state. Use trace for each visit. Only explicit host "
    "effects change values, after a successful guard. Other values persist. Labels do not write facts. "
    "Only route is traversable. Witness steps are hypothetical diagnostics, never applied. A completion "
    "supplies hypothetical initial values only. Conflicts concern the rejected witness. No real authorization."
)


_ACTION_GUIDANCE = (
    "In source_actions mode facts and top-level edges are initial. Follow the trace in order. The host "
    "binds a variable. Verified source wording determines the simulated effect after the guard passes. "
    "Permission never changes approval. Execution models an approval step. Deeming confers effective "
    "approval without an approval act. Revocation clears it. No real events or authority are established. "
    "Only route is traversable. A witness may project a successful prefix before a later block. "
    "Inspect each source rule and arrow before citing it."
)


def _policy_schema(connection, *, create=False):
    schema = connection.execute("SELECT sql FROM sqlite_master WHERE name='sro_route_policies'").fetchone()
    if schema is None and create:
        connection.execute(_SQL)
    elif schema != (_SQL,):
        raise ValueError("Missing or incompatible route policy catalog")


def _validate_binding(binding, collection):
    if type(binding) is not dict or type(binding.get("edge_id")) is not str:
        raise ValueError("Use one explicit binding per arrow ID")
    if "effects" in binding:
        effects = binding["effects"]
        if type(effects) is not dict or not effects or any(type(v) is not bool for v in effects.values()):
            raise ValueError("Effects must assign true or false to one or more scenario names")
        for name in effects:
            _name(name)
    if "action_fact" in binding:
        _name(binding["action_fact"])
        if "rule" not in binding or "effects" in binding:
            raise ValueError("Bind an action to a source rule without manual effects")
    fields = binding.keys() - {"effects", "action_fact"}
    if fields == {"edge_id", "unconditional"} and binding["unconditional"] is True:
        return
    if fields != {"edge_id", "rule", "facts"}:
        raise ValueError("Each binding requires either unconditional=true or a pinned rule and fact mapping")
    ref, names = binding["rule"], binding["facts"]
    if (type(ref) is not dict or set(ref) != {"collection", "name", "snapshot_id", "kind", "id"}
            or ref["collection"] != collection or ref["kind"] != "claim"):
        raise ValueError("Bind an exact claim reference from the diagram's collection")
    _name(ref["name"])
    _name(ref["id"])
    _snapshot(ref["snapshot_id"])
    if type(names) is not dict or any(type(key) is not str for key in names):
        raise ValueError("Map rule fact IDs to scenario names")
    for alias in names.values():
        _name(alias)
    if len(set(names.values())) != len(names):
        raise ValueError("Separate facts within one rule need distinct scenario names")


def _declaration(scope, bindings):
    _collection(scope["collection"])
    _name(scope["name"])
    _snapshot(scope["snapshot_id"])
    if type(scope["graph_id"]) is not str or not scope["graph_id"]:
        raise ValueError("Specify the pinned diagram ID")
    if type(bindings) is not list or not 1 <= len(bindings) <= 1000:
        raise ValueError("Supply 1..1000 edge bindings")
    for binding in bindings:
        _validate_binding(binding, scope["collection"])
    if len({item["edge_id"] for item in bindings}) != len(bindings):
        raise ValueError("Duplicate edge binding")
    profile = _TRANSITIONS if any("effects" in b for b in bindings) else _PROFILE
    if any("action_fact" in b for b in bindings):
        if profile == _TRANSITIONS:
            raise ValueError("Source actions and manual effects require separate policies")
        profile = _SOURCE_ACTIONS
    payload = canonical_json({"profile": profile, "graph": scope,
                              "bindings": sorted(bindings, key=lambda item: item["edge_id"])})
    if len(payload) > _MAX_BYTES:
        raise ValueError("Route policy declaration exceeds 1 MiB")
    return payload


def _rule_inspection(connection, database, ref, loader):
    # An arbitrary imported overlay can copy a proposal author prefix. Require
    # the verified semantic proposal archive behind this exact snapshot.
    row = connection.execute(
        "SELECT min(archive_id) FROM sro_archives WHERE snapshot_id=? AND kind='semantic_proposal'",
        (ref["snapshot_id"],),
    ).fetchone()
    if row[0] is None:
        raise ValueError("A route guard requires an archived v14 or v15 proposal")
    offset, = connection.execute(
        "SELECT count(*) FROM sro_archives WHERE snapshot_id=? AND archive_id<?", (ref["snapshot_id"], row[0]),
    ).fetchone()
    inspection = inspect_ontology(database, **ref, vocabulary_offset=offset,
                                  _connect=lambda: connection, _load_semantics=loader)
    value = inspection["value"]
    archive = value["vocabulary_review"]["archives"][0]
    if (not value["author"].startswith((BOUNDARY_LOGIC_AUTHOR, ACTION_AUTHOR)) or "grounded_rule" not in value
            or archive["archive_id"] != row[0] or archive.get("declaration_origin") != "adapter_fixed_rule_vocabulary"):
        raise ValueError("Bind a source-grounded version 14 or 15 rule")
    return inspection


_CONTRARY = re.compile(
    r"禁止|許可(?:し|され|でき)(?:ない|ません)|認め(?:ない|ません)|してはならない|不許可|不可(?:[。．]|$)"
    r"|(?:must|may) not\b|\bprohibited\b", re.I,
)
_DRAFT = re.compile(r"(?:現時点では|現在は)(?:案|草案|未承認)|(?:草?案|未承認)(?:である|です)|[（(]案[）)]|\bdraft\b", re.I)


def _outside_facts(passage, reading, rule):
    # 立入禁止区域外 contains 禁止 inside a stated condition. Keep an identical
    # word elsewhere in the action visible, even within the same sentence.
    text = passage.text
    for node in rule.get("condition_logic", {}).get("nodes", ()):
        if node["operator"] != "fact":
            continue
        fact = node["quote"]
        span = passage.locate(reading, fact["start"], fact["end"])
        if span is None:
            continue
        start, end = span["start"], span["end"]
        if any(q["passage"] == passage.id and q["kind"] in ("condition", "exception")
               and q["start"] <= start < end <= q["end"] for q in rule["qualifiers"]):
            text = text[:start] + "·" * (end - start) + text[end:]
    return text


def _permission_warnings(value):
    """Veto obvious conflicts in a proposed permission, never infer a grant from keywords."""
    rule = value["grounded_rule"]
    claim = next(c for c in value["claims"] if c["id"] == rule["claim_id"])
    if claim["modality"] != "permitted":
        return []
    target = rule["target"]
    source = next(r for r in value["source_records"] if r["node_id"] == target["source_span"]["node_id"])
    selected = {q["passage"] for q in (
        target, *rule["subjects"], *rule["details"], *rule["qualifiers"], *rule.get("scope", [])
    )}
    warnings = set()
    for passage in passages(source["record"], source["table"]):
        if passage.id not in selected:
            continue
        reading = source["record"][target["source_span"]["field"]]
        if _CONTRARY.search(pdf_layout_fold(_outside_facts(passage, reading, rule))):
            warnings.add("contrary_wording")
        if _DRAFT.search(pdf_layout_fold(passage.text)):
            warnings.add("draft_wording")
        # An exception selector may begin just after the introductory marker.
        for match in re.finditer(r"た\s*だ\s*し", passage.text):
            if not any(q["passage"] == passage.id and q["kind"] == "exception" and q["end"] > match.end()
                       and not passage.text[match.end():q["start"]].strip("、，, \t\r\n　")
                       for q in rule["qualifiers"]):
                warnings.add("uncovered_proviso")
    return sorted(warnings)


def _read_policy(connection, database, collection, policy_id):
    _collection(collection)
    _snapshot(policy_id)
    _policy_schema(connection)
    row = connection.execute(
        "SELECT declaration FROM sro_route_policies WHERE policy_id=? AND collection=? "
        "AND typeof(declaration)='blob' AND length(declaration)<=?", (policy_id, collection, _MAX_BYTES),
    ).fetchone()
    if row is None or sha256(row[0]) != policy_id:
        raise ValueError("Unknown or modified route policy")
    try:
        declaration = json.loads(row[0])
    except RecursionError as error:
        raise ValueError("Invalid route policy declaration") from error
    if (type(declaration) is not dict or type(declaration.get("graph")) is not dict
            or set(declaration) != {"profile", "graph", "bindings"}):
        raise ValueError("Invalid route policy declaration")
    scope, bindings = declaration["graph"], declaration["bindings"]
    if (set(scope) != {"collection", "name", "snapshot_id", "graph_id"} or scope["collection"] != collection
            or _declaration(scope, bindings) != row[0]):
        raise ValueError("Invalid route policy scope")
    graph = inspect_ontology_graph(database, **scope, _connect=lambda: connection)
    edges = {edge["id"] for edge in graph["edges"]}
    refs = {}
    for item in bindings:
        if item["edge_id"] not in edges:
            raise ValueError("A bound arrow does not belong to this diagram")
        if "rule" in item:
            refs[canonical_json(item["rule"])] = item["rule"]
    if len(refs) > MAX_BATCH_INSPECTIONS:
        raise ValueError(f"Use at most {MAX_BATCH_INSPECTIONS} distinct rules per policy")
    rules, indices, size = [], {}, 0
    load = _inspection_loader()
    for key, ref in sorted(refs.items()):
        inspection = _rule_inspection(connection, database, ref, load)
        size += len(canonical_json(inspection))
        if size > MAX_RAW_BYTES:
            raise ValueError("Guard inspections exceed the evidence budget")
        indices[key] = len(rules)
        rules.append(inspection)
    linked, names = {}, set()
    for item in bindings:
        if "rule" not in item:
            continue
        index = indices[canonical_json(item["rule"])]
        value = rules[index]["value"]
        if "effects" in item and value["author"].startswith(ACTION_AUTHOR):
            raise ValueError("Manual effects cannot override version 15 source rules")
        logic = value["grounded_rule"].get("condition_logic", {})
        expected = {n["id"] for n in logic.get("nodes", ()) if n["operator"] == "fact"}
        if set(item["facts"]) != expected:
            raise ValueError("Map every fact ID of this exact rule once")
        names.update(item["facts"].values())
        linked[item["edge_id"]] = index
    if any(item.get("effects", {}).keys() - names for item in bindings):
        raise ValueError("Effects can only set scenario names mapped to verified rule facts")
    guidance = _STATE_GUIDANCE if declaration["profile"] == _TRANSITIONS else _GUIDANCE
    result = {**_receipt(collection), **declaration, "policy_id": policy_id, "guidance": guidance,
              "graph_snapshot_id": graph["graph_snapshot_id"], "active_snapshot_id": graph["active_snapshot_id"],
              "fact_names": sorted(names), "issues": graph["issues"],
              "unbound_edge_ids": sorted(edges - {item["edge_id"] for item in bindings}),
              "rules": [{"reference": rule["reference"], "active_snapshot_id": rule["active_snapshot_id"],
                         "grounded_rule": rule["value"]["grounded_rule"],
                         "warnings": _permission_warnings(rule["value"])} for rule in rules]}
    if declaration["profile"] == _SOURCE_ACTIONS:
        result["source_actions"] = resolve_actions(bindings, linked, result["rules"], rules)
        result["guidance"] = _ACTION_GUIDANCE
    return result, graph, rules, linked


def bind_ontology_graph(database, *, collection="default", name, snapshot_id, graph_id, bindings):
    """Store an immutable policy in an existing ontology. Reordered identical bindings are idempotent."""
    scope = {"collection": collection, "name": name, "snapshot_id": snapshot_id, "graph_id": graph_id}
    payload = _declaration(scope, bindings)
    policy_id = sha256(payload)
    uri = Path(database).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _schema(connection)
        _policy_schema(connection, create=True)
        inserted = connection.execute(
            "INSERT INTO sro_route_policies VALUES (?, ?, ?) ON CONFLICT(policy_id) DO NOTHING",
            (policy_id, collection, payload),
        ).rowcount
        result, _, _, _ = _read_policy(connection, database, collection, policy_id)
    return {**result, "status": "committed", "inserted": bool(inserted)}


def inspect_ontology_policy(database, *, collection="default", policy_id, _connect=None):
    """Verify all policy inputs and return source-bound rule quotes without evaluating facts."""
    with _reader(database, _connect=_connect) as connection:
        return _read_policy(connection, database, collection, policy_id)[0]


def evaluate_ontology_route(database, *, collection="default", policy_id, source_id, target_id, facts,
                            max_hops=8, _connect=None):
    """Read a pinned policy and evaluate walks from the supplied initial facts without persisting changes."""
    with _reader(database, _connect=_connect) as connection:
        policy, graph, rules, linked = _read_policy(connection, database, collection, policy_id)
    if (type(facts) is not dict or facts.keys() - set(policy["fact_names"])
            or any(type(v) is not bool and v is not None for v in facts.values())):
        raise ValueError("Supply only this policy's scenario names with true, false or null")
    bindings = {item["edge_id"]: item for item in policy["bindings"]}
    edges = []
    for arrow in graph["edges"]:
        binding = bindings.get(arrow["id"])
        if binding is None:
            edge = {**arrow, "state": "unavailable", "reason": "unbound"}
        elif "unconditional" in binding:
            edge = {**arrow, "state": "open", "reason": "declared_unconditional"}
        else:
            index = linked[arrow["id"]]
            values = {key: facts.get(alias) for key, alias in binding["facts"].items()}
            assessment = _evaluate_inspection(rules[index], values)
            action = policy.get("source_actions", {}).get(arrow["id"], {})
            state, reason = edge_state(policy["rules"][index], assessment, action.get("action_kind"))
            edge = {**arrow, **action, "state": state, "reason": reason, "rule_index": index,
                    "evaluation": {key: assessment[key] for key in (
                        "claim_status", "modality", "evaluation_performed", "applicability", "requires",
                        "excludes", "condition_result", "facts") if key in assessment}}
        edges.append(edge)
    evaluated = {**graph, "edges": edges}
    scope = {"source_id": source_id, "target_id": target_id, "max_hops": max_hops}
    if policy["profile"] in (_TRANSITIONS, _SOURCE_ACTIONS):
        walk = transition_route(evaluated, **scope, policy=policy, facts=facts)
    else:
        walk = guarded_diagram_route(evaluated, **scope)
        walk = refine_route(evaluated, walk, policy=policy, facts=facts)
    limited = walk.get("consistency", {}).get("status") == "limit_exceeded"
    return {**policy, **walk, "header": graph["header"], "source": graph["source"],
            "facts": {name: facts.get(name) for name in policy["fact_names"]}, "edges": edges,
            "review_required": limited or bool(policy["issues"]) or walk["route_state"] == "unavailable"
            or any(e["state"] == "unavailable" for e in edges)}
