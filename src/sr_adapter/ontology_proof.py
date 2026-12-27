"""Read-only proofs for simulated, source-pinned approval routes.

Replay validates the history and temporal rules before SQLite assembles the
support graph. The host opts into either a downstream impact comparison or
a reverse search. Only inspection of the referenced sources earns citations.
"""

from .approval_authority import (
    _identifier, _visible_grants, consumer_specs, scope_key, with_revocation_impact,
)
from .approval_history import without_revocation
from .approval_time import instant
from .knowledge import sha256
from .ontology_restoration import validate_restoration
from .tables import canonical_json


def validate_proof(options):
    if type(options) is dict and set(options) == {"restoration"}:
        return validate_restoration(options["restoration"])
    if type(options) is not dict or set(options) - {"compare_revocation_of"}:
        raise ValueError("Supply proof={}, one compare_revocation_of grant ID or restoration options")
    if options:
        _identifier(options["compare_revocation_of"])


def compare_replay(policy, rules, replay, root):
    """Same instant, scope and verified prefix. Never remove another event."""
    selected = replay[0]["scope"]
    at = replay[0]["as_of"]

    def histories(view):
        return {**view[2], scope_key(selected): view[0]}

    observed = histories(replay)
    omitted, control = without_revocation(policy, rules, observed, at, root, selected=selected)
    impact = with_revocation_impact(policy, at, root, observed, replay[3], omitted, histories(control), control[3])
    return control, impact


def _support(connection, grants, seeds):
    """Recursive union of parents, qualifying actors, alternatives and changes.

    The input is the validated projection, never unchecked JSON from a blob.
    Bind each distinct ID once (at most 128) even with shared prerequisites.
    SQL syntax depends only on counts. UNION terminates on shared subgraphs.
    """
    if not seeds:
        return []
    links = set()
    for key, grant in grants.items():
        if grant["parent_id"] is not None:
            links.add((key, grant["parent_id"]))
        for term in grant.get("approval_check", {}).get("terms", ()):
            for field in ("decision", "changed_by"):
                if field in term:
                    for event in (term[field], *term[field].get("guard_support", ())):
                        links.add((key, event["signer"]["grant_id"]))
    values = sorted(seeds | {key for link in links for key in link})
    if not set(values) <= grants.keys():
        raise ValueError("Incomplete grant projection for route proof")
    parameters = {key: f"?{i}" for i, key in enumerate(values, 1)}
    parents = "VALUES " + ",".join(f"({parameters[a]},{parameters[b]})" for a, b in sorted(links)) if links else (
        "SELECT NULL,NULL WHERE 0"
    )
    start = ",".join(f"({parameters[key]})" for key in sorted(seeds))
    rows = connection.execute(f"""
        WITH RECURSIVE dependencies(child, parent) AS ({parents}),
        support(id) AS (
            VALUES {start}
            UNION
            SELECT d.parent FROM dependencies d JOIN support s ON s.id=d.child
        )
        SELECT id FROM support ORDER BY id
    """, values)
    return [row[0] for row in rows]


def _check(value):
    # The parent links in the grant table reconstruct the exact chain.
    return {k: v for k, v in value.items() if k != "chain"}


def _ref(graph, claim_id):
    return {k: graph[k] for k in ("collection", "name", "snapshot_id")} | {"kind": "claim", "id": claim_id}


def _cancellation(event, root, grants):
    grant = grants.get(root, {})
    return {
        "kind": "approval_revocation", "origin": "simulated_history",
        "actor_id": event["signer"]["actor_id"], "acting_for": event["scope"]["principal_id"],
        "approval_object_id": event["scope"]["object_id"], "operation_id": event["scope"]["operation_id"],
        "prerequisite_for_grant": root, "grant_holder": grant.get("actor_id"),
        "ledger_withdrawal": "withdrawal:" + root if "withdrawal" in grant else None,
    }


class _Proof:
    """Deduplicate scoped events and claim references across the two walks."""

    def __init__(self, result, histories):
        self.result = result
        # Each dated guard reads only the last state change in its own
        # scope. Permission-only records never become decision predecessors.
        self.previous = {}
        for audit in histories:
            previous = None
            for event in audit["events"]:
                if previous and event["guard_at_event"]["derived"]:
                    self.previous[scope_key(event["scope"]), event["at"]] = previous
                if event["action_kind"] != "permission":
                    previous = event
        self.edges = {edge["id"]: (f"arrow:{i}", edge) for i, edge in enumerate(result["edges"])}
        self.consumers = consumer_specs(result)
        # Compound rules can bind conditions and exceptions to different
        # scenario names even when all input values happen to be identical.
        self.compound_facts = {b["edge_id"]: b["facts"] for b in result["bindings"] if len(b.get("facts", {})) > 1}
        self.arrows = {}
        self.events = {}
        self.identities = {}
        self.seeds = set()
        self.sources = {}
        self.lines = {}
        self.focus = {}

    def rule(self, index):
        code = f"rule:{index}"
        self.sources[code] = self.result["rules"][index]["reference"]
        return code

    def arrow(self, identity):
        code, edge = self.edges[identity]
        if code in self.arrows:
            return code
        row = {k: edge[k] for k in ("source_id", "target_id")}
        if "claim_id" in edge:
            self.sources[code] = _ref(self.result["graph"], edge["claim_id"])
            self.lines[code] = edge["anchor"]["line"]
        if "rule_index" in edge:
            row["rule"] = self.rule(edge["rule_index"])
            row["warnings"] = self.result["rules"][edge["rule_index"]]["warnings"]
        if identity in self.compound_facts:
            row["fact_aliases"] = self.compound_facts[identity]
        if identity in self.result["source_actions"]:
            action = self.result["source_actions"][identity]
            if "source_constraints" in action:
                row["source_constraints"] = action["source_constraints"]
        if identity in self.consumers:
            row["authorization"] = self.consumers[identity]
            requirement = self.result.get("source_requirements", {}).get(identity)
            row["authorization_origin"] = "source_rule" if requirement else "host"
            if requirement:
                row["requirement_rule"] = self.rule(requirement["rule_index"])
        self.arrows[code] = row
        return code

    def event(self, value, scope, *, seed=True):
        grant = value["signer"]["grant_id"]
        if seed:
            self.seeds.add(grant)
        # At most one event per instant per scope, including in the control
        # (which can only remove one event).
        key = scope_key(scope), value["at"]
        if key not in self.identities:
            name = f"event:{len(self.events)}"
            self.identities[key] = name
            self.events[name] = {
                "scope": scope, "arrow": self.arrow(value["edge_id"]),
                **{k: value[k] for k in ("at", "action_kind", "signer", "guard_at_event")},
                "authority_at_event": _check(value["authority_at_event"]),
            }
            if value["action_kind"] == "revocation":
                # An approval event has its own scope. A literal withdrawal
                # belongs to the ledger and can coexist at the same instant.
                self.events[name]["revokes"] = "approval"
            if "expires_at" in value:
                self.events[name]["expires_at"] = value["expires_at"]
            if key in self.previous:
                self.events[name]["guard_decision"] = self.event(self.previous[key], scope, seed=seed)
        return self.identities[key]

    def approval(self, audit):
        row = {k: audit[k] for k in ("scope", "status", "origin", "expires_at")}
        event = audit.get("decision")
        if "decision_index" in audit:
            event = audit["events"][audit["decision_index"]]
        if event:
            row["decision"] = self.event(event, audit["scope"])
            row["authority_at_query"] = _check(audit["authority_at_query"])
        return row

    def walk(self, walk):
        related, trace = {}, []
        for step in walk["trace"]:
            row = {k: v for k, v in step.items() if k != "edge_id"}
            row["arrow"] = self.arrow(step["edge_id"])
            if "authority_check" in step:
                check = step["authority_check"]
                row["authority_check"] = _check(check)
                if check.get("chain"):
                    self.seeds.add(check["chain"][-1])
                for term in check.get("terms", ()):
                    i = term["approval_index"]
                    related[str(i)] = self.approval(walk["related_approvals"][i])
            trace.append(row)
        view = {k: walk[k] for k in ("route_state", "review_required", "facts")}
        view.update(approval=self.approval(walk["approval_history"]), trace=trace,
                    traversable=walk["route"] is not None)
        if related:
            view["related_approvals"] = related
        if "consistency" in walk:
            info = walk["consistency"].copy()
            for field in ("conflict_edge_ids", "rejected_witness_edge_ids"):
                if field in info:
                    info[field] = [self.arrow(key) for key in info[field]]
            view["consistency"] = info
        return view

    def gate(self, check, *, seed=False):
        terms = []
        for item in check["terms"]:
            term = dict(item)
            for field in ("decision", "changed_by"):
                if field in item:
                    term[field] = self.event(item[field], item["scope"], seed=seed)
            for field in ("authority_at_issue", "authority_at_query"):
                if field in item:
                    term[field] = _check(item[field])
            terms.append(term)
        return {**check, "terms": terms}

    def impact(self, result, control):
        impact = result["revocation_impact"]
        root = impact["grant_id"]
        self.focus["grant:" + root] = None
        event = impact["revocation"]
        revocation = self.event(event, event["scope"])
        self.focus[self.events[revocation]["arrow"]] = None
        cancellation = _cancellation(event, root, result["grants"])
        groups = {}
        for grant in impact["grants"]:
            key = grant["without_revocation"], grant["observed"]
            groups.setdefault(key, []).append(grant["grant_id"])
            self.seeds.add(grant["grant_id"])
        decisions = []
        for row in impact["decisions"]:
            hit = result["hits"][row["hit_index"]]
            decisions.append({"event": self.event(hit, hit["scope"]),
                              **{k: row[k] for k in ("without_revocation", "observed", "lost")}})
        return {
            "comparison": impact["comparison"], "grant_id": root, "revocation": revocation,
            "cancellation": cancellation,
            "without_revocation": self.walk(control),
            # At issuance the observed gate may only name the canceller.
            # Seed the distinct signer and their ancestors in the control.
            "gate_without_revocation": self.gate(impact["approval_without_revocation"], seed=True),
            "dependent_grants": len(impact["grants"]),
            "predecessors": {g["grant_id"]: g["path"][-2] for g in impact["grants"] if len(g["path"]) > 1},
            "grants": [{"without_revocation": a, "observed": b, "ids": ids} for (a, b), ids in groups.items()],
            "decisions": decisions, "lost_grants": impact["lost_grants"], "lost_decisions": impact["lost_decisions"],
        }

    def ledger(self, connection, grants):
        rows, gates = {}, {}
        authority = self.result["authority"]["graph"]
        for key in _support(connection, grants, self.seeds):
            grant = grants[key]
            code = "grant:" + key
            self.sources[code] = _ref(authority, grant["source"]["claim_id"])
            self.lines[code] = grant["source"]["line"]
            rows[key] = {k: v for k, v in grant.items() if k not in (
                "source", "chain", "approval_requirement", "approval_check", "withdrawal",
            )}
            if "withdrawal" in grant:
                item = grant["withdrawal"]
                rows[key]["withdrawn_at"] = item["at"]
                self.withdrawal(key, item)
            if "approval_check" in grant:
                check = grant["approval_check"]
                gates[key] = self.gate(check)
                # A loss may have stopped here, or the branch may have
                # failed before the cancellation under investigation.
                if (len(check["terms"]) > 1 or any("changed_by" in t for t in check["terms"])
                        or check["allowed"] and any(t["status"] != "active" for t in check["terms"])):
                    self.focus[code] = None
                if len(check["terms"]) > 1:
                    for term in check["terms"]:
                        if "decision" in term:
                            original = term["decision"]
                            self.focus["grant:" + original["signer"]["grant_id"]] = None
                            self.focus[self.arrow(original["edge_id"])] = None
                            self.focus[self.rule(original["rule_index"])] = None
        return rows, gates

    def withdrawal(self, key, item):
        code = "withdrawal:" + key
        self.sources[code] = _ref(self.result["authority"]["graph"], item["source"]["claim_id"])
        self.lines[code] = item["source"]["line"]
        self.focus[code] = None
        return code


def build_route_proof(connection, result, inputs, signer, control, impact, *, policy, replay, restore=None):
    """Construct a content-addressed certificate without writing to the database."""
    proof = _Proof(result, (replay[0], *replay[2].values()))
    authority, history = result["authority"], result["approval_history"]
    validity = result["validity"]
    rule = proof.rule(validity["rule_index"])
    body = {
        **{k: result[k] for k in ("status", "collection", "policy_id", "source_id", "target_id", "max_hops",
                                  "readback_verified", "semantic_validation")},
        "profile": "ontology_route_proof/1", "policy_profile": result["profile"],
        "history_id": history["history_id"], "as_of": history["as_of"], "inputs": inputs, "signer": signer,
        "issuer_id": authority["issuer_id"], "decision_dependency": authority["dependency"],
        "validity": {"rule": rule, **{k: validity[k] for k in ("days", "action_fact", "explicit_fact")}},
        "historical": (result["graph"]["snapshot_id"] != result["active_snapshot_id"]
                       or authority["graph"]["snapshot_id"] != result["authority_graph"]["active_snapshot_id"]
                       or any(r["reference"]["snapshot_id"] != r["active_snapshot_id"] for r in result["rules"])),
        "issue_lines": [issue["anchor"]["line"] for issue in result["issues"]],
        "evidence_included": False, **proof.walk(result),
    }
    grants = result["authority_graph"]["grants"]
    if impact is not None:
        body["impact"] = proof.impact(impact, control)
        grants = grants | impact["grants"]
    if restore is not None:
        body["restoration"] = restore.build(proof)
    # A downstream decision may itself read a prior decision signed by
    # someone outside the impact set. Project only genuinely needed chains.
    missing = proof.seeds - grants.keys()
    if missing:
        ledger = policy["authority_graph"]["grants"]
        needed = {parent for key in missing for parent in ledger[key]["chain"]}
        grants = grants | _visible_grants(ledger, needed, instant(history["as_of"]), replay[3])
    rows, gates = proof.ledger(connection, grants)
    if restore is not None:
        for code, item in body["restoration"]["historical"]["candidates"].items():
            root = item["via"][-1]["conditional_grant"] if item["via"] else None
            item["cancellation"] = _cancellation(proof.events[code], root, grants)
    forward = body.get("restoration", {}).get("forward")
    if forward:
        # A later ledger withdrawal can affect an explicitly requested
        # horizon. Do not backfill that fact into the observed grant rows.
        horizon = instant(forward["as_of"])
        for key in rows:
            item = policy["authority_graph"]["grants"][key].get("withdrawal")
            if item and "withdrawn_at" not in rows[key] and instant(item["at"]) <= horizon:
                forward.setdefault("withdrawals", {})[proof.withdrawal(key, item)] = item["at"]
    for event in proof.events.values():
        if (event["signer"]["grant_id"] not in rows or event["arrow"] not in proof.sources
                or proof.arrows[event["arrow"]].get("rule") not in proof.sources):
            raise ValueError("Incomplete authority or source coverage for a proof event")
    focus = proof.focus
    for step in body["trace"]:
        focus[step["arrow"]] = None
        arrow = proof.arrows[step["arrow"]]
        for field in ("rule", "requirement_rule"):
            if field in arrow:
                focus[arrow[field]] = None
    if restore is not None:
        focus[rule] = None
    if "decision" in body["approval"]:
        decision = proof.events[body["approval"]["decision"]]
        if restore is not None:
            focus[decision["arrow"]] = None
            focus[proof.arrows[decision["arrow"]]["rule"]] = None
        focus["grant:" + decision["signer"]["grant_id"]] = None
        focus[decision["arrow"]] = None
        failed = body["approval"]["authority_at_query"].get("failed_grant_id")
        if failed:
            focus["grant:" + failed] = None
    for code in list(focus):
        row = proof.arrows.get(code, {})
        for field in ("rule", "requirement_rule"):
            if field in row:
                focus[row[field]] = None
    focus[rule] = None
    # Keep the decisive exceptions first when a host has a small budget.
    # A deeper review can open every conditional clause independently.
    for key in gates:
        focus["grant:" + key] = None
    if impact is not None:
        actor = proof.events[body["impact"]["revocation"]]["signer"]
        focus["grant:" + actor["grant_id"]] = None
    if forward:
        preferred = [row["changes"] for row in forward.get("frontier", ())]
        for plan in preferred + forward["plans"]:
            for code in plan:
                action = forward["candidates"][code]
                focus["grant:" + action["signer"]["grant_id"]] = None
                focus[action["arrow"]] = None
                focus[proof.arrows[action["arrow"]]["rule"]] = None
    for event in proof.events.values():
        arrow = event["arrow"]
        focus[arrow] = None
        focus[proof.arrows[arrow]["rule"]] = None
    body.update(grants=rows, gates=gates, events=proof.events, arrows=proof.arrows,
                suggested_sources=[key for key in focus if key in proof.sources], sources=proof.sources, source_lines=proof.lines)
    return {**body, "proof_id": sha256(canonical_json(body))}
