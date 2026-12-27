"""Reverse a scoped, simulated route proof, then verify each proposal by replay.

Two separate spaces have unit costs. Omit observed approval cancellations
from the verified prefix, or append host-proposed approvals to an intact
history. Optional planning compares several costs of future approvals.
Neither operation writes data or manufactures a new grant.
"""
from collections import defaultdict, deque
import json

from .approval_authority import _visible_grants, scope_key
from .approval_history import (
    SCOPED_EVENT_FIELDS, HistoryLimit, RejectedAction, _declaration, _replay, validate_event,
)
from .approval_search import minimum_changes
from .approval_time import instant, utc
from .knowledge import sha256
from .recovery_plans import plan_recovery, validate_planning, validate_work
from .tables import canonical_json

_MAX_PROPOSALS = 32


def _offer(item, spec):
    if "planning" not in spec:
        return item, None
    if type(item) is not dict or "work" not in item:
        raise ValueError("Every planned approval requires explicit work estimates")
    return {k: v for k, v in item.items() if k != "work"}, validate_work(item["work"])


def validate_restoration(options):
    if type(options) is not dict or set(options) - {"max_checks", "forward"}:
        raise ValueError("Supply restoration={} or max_checks and/or forward")
    limit = options.get("max_checks", 256)
    if type(limit) is not int or not 1 <= limit <= 1024:
        raise ValueError("Use an integer max_checks in 1..1024 per search")
    if "forward" not in options:
        return
    spec = options["forward"]
    if (type(spec) is not dict or set(spec) - {"planning"} != {"as_of", "events"}
            or type(spec["events"]) is not list or not 1 <= len(spec["events"]) <= _MAX_PROPOSALS):
        raise ValueError("Supply a forward as_of and 1..32 proposed approval events")
    horizon = instant(spec["as_of"])
    if "planning" in spec:
        validate_planning(spec["planning"])
    for offer in spec["events"]:
        item, _ = _offer(offer, spec)
        _, at = validate_event(item, scoped=True)
        if at > horizon:
            raise ValueError("Proposals must fall within the forward horizon")
    if len(canonical_json(spec)) > 65536:
        raise ValueError("Forward proposals exceed 64 KiB")


def _distances(edges, start, source, target):
    links = defaultdict(list)
    for edge in edges:
        links[edge[source]].append(edge[target])
    steps = {start: 0}
    queue = deque([start])
    while queue:
        key = queue.popleft()
        for other in links[key]:
            if other not in steps:
                steps[other] = steps[key] + 1
                queue.append(other)
    return steps


def _roots(proof, selected):
    """Include parallel consumers, even if a different blocked witness was shown."""
    result = proof.result
    roots = {scope_key(selected): None}
    # Like the route walker, stop on first arrival. A query returning
    # to its own starting point still needs a nonempty path.
    source, target = result["source_id"], result["target_id"]
    edges = [e for e in result["edges"] if source == target or e["source_id"] != target]
    forward = _distances(edges, source, "source_id", "target_id")
    reverse = _distances(edges, target, "target_id", "source_id")
    bound = result["max_hops"]
    for edge in edges:
        spec = proof.consumers.get(edge["id"], {})
        if ("requires" not in spec or spec["principal_id"] != selected["principal_id"]
                or spec["operation_id"] != selected["operation_id"]
                or forward.get(edge["source_id"], bound) + 1 + reverse.get(edge["target_id"], bound) > bound):
            continue
        for requirement in next(iter(spec["requires"].values())):
            key = requirement["principal_id"], selected["object_id"], requirement["operation_id"]
            roots.setdefault(key, edge["id"])
    return roots


def _dependencies(roots, grants, histories, selected, signer, proposals):
    """Find one shortest structural path per approval scope, goal first.

    Traverse the parents of each signing grant, including earlier signers
    that can reappear after an omission. Keep all alternatives of any/all.
    The path explains candidate discovery only. Full replay decides success.
    """
    signers = defaultdict(list)
    for key, audit in histories.items():
        # Prefer the latest qualifying signer at the gate's start. A new
        # approval at query time cannot replace the original one.
        for event in reversed(audit["events"]):
            if event["action_kind"] in ("execution", "deemed"):
                signers[key].append((event["signer"]["grant_id"], event))
    if signer and signer["grant_id"] in grants:
        grant = grants[signer["grant_id"]]
        if grant["actor_id"] == signer["actor_id"] and all(grant[k] == v for k, v in selected.items()):
            signers[scope_key(selected)].append((signer["grant_id"], None))
    for name, item in proposals.items():
        signers[scope_key(item["scope"])].append((item["signer"]["grant_id"], name))

    paths = {key: (arrow, []) for key, arrow in roots.items()}
    queue = deque(roots)
    while queue:
        key = queue.popleft()
        arrow, path = paths[key]
        anchor = instant(grants[path[-1][1]]["starts_at"]) if path else None
        for leaf, event in signers[key]:
            # Only prior *recorded* decisions can have qualified this grant.
            # Keep the upstream scopes of a proposed signer even if its timing
            # is wrong. That disqualifies a trial, not independent alternatives.
            if anchor is not None and isinstance(event, dict) and instant(event["at"]) >= anchor:
                continue
            for grant_id in reversed(grants[leaf]["chain"]):
                for term in grants[grant_id].get("approval_requirement", {}).get("terms", ()):
                    other = scope_key(term["scope"])
                    if other not in paths:
                        paths[other] = arrow, [*path, (leaf, grant_id, event)]
                        queue.append(other)
    return paths


def _path(proof, path):
    arrow, links = path
    steps = []
    for leaf, grant, event in links:
        proof.seeds.add(leaf)
        code = proof.event(event, event["scope"]) if isinstance(event, dict) else event
        steps.append({"decision": code, "signing_grant": leaf, "conditional_grant": grant})
    return {"consumer": proof.arrow(arrow) if arrow else None, "via": steps}


def _key(event):
    return scope_key(event["scope"]), instant(event["at"])


def _proposals(policy, spec, observed_at):
    grants = policy["authority_graph"]["grants"]
    bindings = {b["edge_id"]: b for b in policy["bindings"]}
    derived = {policy["validity"][k] for k in ("action_fact", "explicit_fact")}
    normalized, estimates = {}, {}
    for offer in spec["events"]:
        raw, work = _offer(offer, spec)
        _, at = validate_event(raw, scoped=True, actions=policy["source_actions"])
        if at <= observed_at:
            raise ValueError("Append only strictly after the observed as_of")
        item = dict(raw, at=utc(at))
        grant = grants.get(item["signer"]["grant_id"])
        if not grant or grant["actor_id"] != item["signer"]["actor_id"] or any(
                grant[k] != v for k, v in item["scope"].items()):
            raise ValueError("Each proposed signer must identify a grant for the exact scope")
        edge = item["edge_id"]
        kind = policy["source_actions"][edge]["action_kind"]
        if kind not in ("execution", "deemed") or item["facts"].keys() - (set(bindings[edge]["facts"].values()) - derived):
            raise ValueError("Propose approval or deeming actions with external guard facts only")
        code = canonical_json(item)
        if code in normalized:
            raise ValueError("Duplicate proposed approval")
        normalized[code] = item
        if work is not None:
            estimates[code] = work
    ordered = sorted(normalized, key=lambda k: (instant(normalized[k]["at"]), scope_key(normalized[k]["scope"]), k))
    offers = {f"proposal:{i}": code for i, code in enumerate(ordered)}
    return ({key: normalized[code] for key, code in offers.items()},
            {key: estimates[code] for key, code in offers.items() if code in estimates})


class RestorationSearch:
    """The verified snapshot, proof and route evaluator are shared by every trial."""

    def __init__(self, *, options, policy, rules, replay, signer, walk):
        self.policy, self.rules, self.walk = policy, rules, walk
        self.selected, self.signer = replay[0]["scope"], signer
        self.histories = {**replay[2], scope_key(self.selected): replay[0]}
        self.approvals = replay[3]
        self.at = instant(replay[0]["as_of"])
        self.observed = {_key(event): event for audit in self.histories.values() for event in audit["events"]}
        self.prefix = {key: {k: e[k] for k in SCOPED_EVENT_FIELDS} for key, e in self.observed.items()}
        self.limit = options.get("max_checks", 256)
        self.forward = options.get("forward")

    def build(self, proof):
        self.proof = proof
        roots = _roots(proof, self.selected)
        grants = self.policy["authority_graph"]["grants"]

        def dependencies(proposals):
            return _dependencies(roots, grants, self.histories, self.selected, self.signer, proposals)

        proposed, work = _proposals(self.policy, self.forward, self.at) if self.forward else ({}, {})
        result = {"profile": "ontology_route_restoration/1", "metric": "event_count", "simulation_only": True,
                  "historical": self._historical(dependencies({}))}
        if proposed:
            result["forward"] = self._forward(dependencies(proposed), proposed, work)
            self._prefix_gates(result["forward"])
        return result

    def _prefix_gates(self, forward):
        """Connect grants starting after observation to earlier decisions.

        Append scenarios require the entire history at observation. No
        future events can enter this baseline. Each trial has a separate
        replay that also accounts for its proposed events.
        """
        if self.approvals is None:
            return
        horizon = instant(forward["as_of"])
        ledger = self.policy["authority_graph"]["grants"]
        chains = {parent for key in self.proof.seeds for parent in ledger[key]["chain"]}
        if not any("approval_requirement" in ledger[k] and self.at < instant(ledger[k]["starts_at"]) <= horizon
                   for k in chains):
            return
        visible = _visible_grants(ledger, chains, horizon, self.approvals)
        for key, grant in visible.items():
            if "approval_check" in grant and self.at < instant(grant["starts_at"]) <= horizon:
                gate = self.proof.gate(grant["approval_check"], seed=True)
                forward.setdefault("prefix_gates", {})[key] = gate

    def _trial(self, at, events, proposed=None):
        proposed = proposed or {}
        # Reconstruct the input declaration, never carry forward a previously
        # derived guard, expiry, signer check or state. Revalidate *all* scopes.
        try:
            data = _declaration(self.policy, events)
            replay = _replay(self.policy, self.rules, json.loads(data)["events"], at, self.selected)
        except HistoryLimit:
            return {"outcome": "undetermined", "reason": "history_limit"}
        except RejectedAction as exc:
            outcome = "undetermined" if exc.reason in ("missing_facts", "review_required", "rule_unavailable") else "rejected"
            row = {"outcome": outcome, "reason": exc.reason}
            if _key(exc.event) in proposed:
                row["failed_proposal"] = proposed[_key(exc.event)]
            return row
        replay[0].update(as_of=utc(at), scope=self.selected)
        result = self.walk(replay)
        state = result["route_state"]
        outcome = "undetermined" if result["review_required"] or state in ("unavailable", "undetermined") else state
        row = {"outcome": outcome, "approval_status": replay[0]["status"]}
        if outcome != "reachable":
            return row

        def reference(scope, event):
            key = scope_key(scope), instant(event["at"])
            if key in proposed:
                return proposed[key]
            # An observed code always carries the original guard, even if
            # omitting another action changed that input during replay.
            return self.proof.event(self.observed[key], scope)

        row.update(declaration_sha256=sha256(data), route=[self.proof.arrow(step["edge_id"]) for step in result["trace"]])
        if "decision_index" in replay[0]:
            row["approval_decision"] = reference(self.selected, replay[0]["events"][replay[0]["decision_index"]])
        # A different branch may have won. Include independent signers even
        # when the original witness did not consult this consumer at all.
        for i, step in enumerate(result["trace"]):
            for term in step.get("authority_check", {}).get("terms", ()):
                if term["satisfied"]:
                    item = result["related_approvals"][term["approval_index"]]
                    row.setdefault("coapprovals", []).append(
                        {"step": i, "decision": reference(item["scope"], item["decision"])})
        return row

    def _historical(self, paths):
        proof = self.proof
        candidates, keys = {}, {}
        for key, path in paths.items():
            previous = None
            for item in self.histories.get(key, {}).get("events", ()):
                if item["action_kind"] == "revocation":
                    name = proof.event(item, item["scope"])
                    keys[name] = _key(item)
                    row = _path(proof, path)
                    if previous:
                        row["previous_decision"] = proof.event(previous, previous["scope"])
                    candidates[name] = row
                    if row["via"]:
                        proof.focus["grant:" + row["via"][-1]["conditional_grant"]] = None
                    arrow = proof.events[name]["arrow"]
                    proof.focus[arrow] = None
                    proof.focus[proof.arrows[arrow]["rule"]] = None
                    proof.focus["grant:" + item["signer"]["grant_id"]] = None
                    if previous and previous["action_kind"] == "deemed":
                        proof.focus[proof.arrow(previous["edge_id"])] = None
                        proof.focus[proof.rule(previous["rule_index"])] = None
                if item["action_kind"] != "permission":
                    previous = item

        def omit(names):
            excluded = {keys[name] for name in names}
            return self._trial(self.at, [item for key, item in self.prefix.items() if key not in excluded])

        groups = [[name] for name in sorted(keys, key=keys.get)]
        return {"operation": "omit_approval_revocation", "as_of": utc(self.at), "candidates": candidates,
                **minimum_changes(groups, omit, self.limit)}

    def _forward(self, paths, proposals, work):
        proof, spec = self.proof, self.forward
        at = instant(spec["as_of"])
        candidates, groups = {}, defaultdict(list)
        for name, item in proposals.items():
            key = scope_key(item["scope"])
            if key not in paths:
                raise ValueError("Propose approvals only on the selected route's dependency scopes")
            proof.seeds.add(item["signer"]["grant_id"])
            edge = item["edge_id"]
            candidates[name] = {
                **{k: v for k, v in item.items() if k != "edge_id"},
                "action_kind": self.policy["source_actions"][edge]["action_kind"], "arrow": proof.arrow(edge),
                **_path(proof, paths[key]),
            }
            groups[_key(item)].append(name)

        def append(names, when=at):
            return self._trial(when, [*self.prefix.values(), *(proposals[name] for name in names)],
                               {_key(proposals[name]): name for name in names})

        if work:
            actions = [
                {"id": name, "slot": f"slot:{i}", "at": proposals[name]["at"],
                 "actor_id": proposals[name]["signer"]["actor_id"], **work[name]}
                for i, choices in enumerate(groups.values()) for name in choices
            ]
            result = plan_recovery(actions, observed_at=utc(self.at), as_of=utc(at),
                                   planning=spec["planning"], max_checks=self.limit,
                                   evaluate=lambda names, ready: _endpoints(append, names, instant(ready), at))
        else:
            result = minimum_changes(list(groups.values()), append, self.limit)
        return {"operation": "append_approval", "as_of": utc(at), "candidates": candidates, **result}


def _endpoints(append, names, ready, horizon):
    """A schedule must open the route when ready and retain it at the horizon."""
    first = append(names, ready)
    result = first
    if ready < horizon and first["outcome"] == "reachable":
        result = {**append(names, horizon), "ready_result": first, "checked_at": utc(horizon)}
    else:
        result = {**first, "checked_at": utc(ready)}
    if result["outcome"] in ("not_found_within_limit", "contradictory"):
        result.update(reason=result["outcome"], outcome="blocked")
    return result
