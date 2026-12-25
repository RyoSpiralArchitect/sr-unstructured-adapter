"""Source-pinned grant and delegation paths for simulated approvals.

The host explicitly selects the issuer, the authority graph and the lifetime
rule. Plain workflow arrow labels never establish a right. Each use names an
exact grant, so a parallel grant cannot take over a revoked chain.
"""
from collections import defaultdict, deque
from graphlib import CycleError, TopologicalSorter
import re

from .approval_time import instant, utc
from .local_ontology import _name, _snapshot

_RIGHTS = {"承認": "approve", "みなし": "deem", "取消": "revoke", "委任": "delegate"}
_REQUIRED = {"execution": "approve", "permission": "approve", "deemed": "deem", "revocation": "revoke"}
_SCOPE_KEYS = ("principal_id", "object_id", "operation_id")
_MAX_GRANTS = 128
_MAX_DEPTH = 8


def _identifier(value):
    if type(value) is not str or len(value) > 64 or not re.fullmatch(r"\w+(?:-\w+)*", value):
        raise ValueError("Use exact approval IDs of 1..64 word characters with optional internal hyphens")


def _fields(item, keys):
    if type(item) is not dict or set(item) != set(keys):
        raise ValueError("Missing or unexpected approval authority fields")
    for key in keys:
        _identifier(item[key])


def scope_key(scope):
    _fields(scope, _SCOPE_KEYS)
    return tuple(scope[field] for field in _SCOPE_KEYS)


def validate_signer(signer):
    _fields(signer, ("actor_id", "grant_id"))


def validate_authority(config, collection):
    if (type(config) is not dict or set(config) - {"grant_approvals"} != {"graph", "issuer_id", "dependency"}
            or ("grant_approvals" in config and config["grant_approvals"] is not True)
            or config["dependency"] not in ("at_event", "continuous")):
        raise ValueError("Specify one authority graph, issuer, at_event or continuous, and optionally grant_approvals=true")
    _identifier(config["issuer_id"])
    graph = config["graph"]
    if (type(graph) is not dict or set(graph) != {"collection", "name", "snapshot_id", "graph_id"}
            or graph["collection"] != collection):
        raise ValueError("Pin an authority graph in this collection")
    _name(graph["name"])
    _name(graph["graph_id"])
    _snapshot(graph["snapshot_id"])


def validate_consumer(binding, roles):
    """Pin which principal and operation a downstream approval guard consumes."""
    consumes = "action_fact" not in binding and bool(set(binding.get("facts", {}).values()) & roles)
    if consumes != ("authorization" in binding or "requirement_rule" in binding):
        raise ValueError("Only approval consumers require an authorization scope")
    if not consumes or "requirement_rule" in binding:
        return
    validate_requirement(binding["authorization"])


def validate_requirement(spec):
    if type(spec) is not dict or set(spec) - {"requires", "distinct_actors"} != {"principal_id", "operation_id"}:
        raise ValueError("Pin the consumer's principal and operation")
    _identifier(spec["principal_id"])
    _identifier(spec["operation_id"])
    if "distinct_actors" in spec and (type(spec["distinct_actors"]) is not bool or "requires" not in spec):
        raise ValueError("Use a Boolean distinct_actors only with additional approvals")
    if "requires" not in spec:
        return
    condition = spec["requires"]
    if type(condition) is not dict or set(condition) not in ({"all"}, {"any"}):
        raise ValueError("Use one all or any list of additional approvals")
    required, = condition.values()
    if type(required) is not list or not 1 <= len(required) <= 8:
        raise ValueError("Supply 1..8 additional approval requirements")
    seen = {(spec["principal_id"], spec["operation_id"])}
    for item in required:
        _fields(item, ("principal_id", "operation_id", "level"))
        key = item["principal_id"], item["operation_id"]
        if key in seen or item["level"] not in ("effective", "explicit"):
            raise ValueError("Use distinct approval scopes and effective or explicit levels")
        seen.add(key)


def _source(edge):
    return {"claim_id": edge["claim_id"], "line": edge["anchor"]["line"]}


def _grant_requirement(key, suffix):
    """A decision about this exact grant occupies its own reserved object."""
    modes = {"成立時": "at_issue", "継続": "continuous"}
    operators = {"全て": "all", "いずれか": "any"}
    levels = {"明示": "explicit", "有効": "effective"}
    if (len(suffix) != 4 or suffix[0] != "要承認" or suffix[1] not in modes
            or suffix[2] not in operators):
        raise ValueError("Use an explicit issue-time or continuous grant approval requirement")
    terms, seen = [], set()
    for item in suffix[3].split(","):
        fields = item.split(":")
        if len(fields) != 3 or fields[2] not in levels or len(terms) >= 8:
            raise ValueError("Require 1..8 grant approvals with principal, operation and level")
        scope = {"principal_id": fields[0], "object_id": "grant-" + key, "operation_id": fields[1]}
        identity = scope_key(scope)
        if identity in seen:
            raise ValueError("Require distinct grant approval scopes")
        seen.add(identity)
        terms.append({"scope": scope, "level": levels[fields[2]]})
    return {"dependency": modes[suffix[1]], "operator": operators[suffix[2]], "terms": terms}


def approval_order(grants):
    """Order whole scopes, including indirect delegations, before replaying any event.

    Even a dormant branch of an alternative must have independent foundations.
    This also rules out bootstrapping a grant with a decision it authorizes.
    """
    dependencies = defaultdict(set)
    for grant in grants.values():
        key = tuple(grant[k] for k in _SCOPE_KEYS)
        dependencies[key].update(scope_key(term["scope"])
                                 for term in grant.get("approval_requirement", {}).get("terms", ()))
    required = set().union(*dependencies.values())
    reserved = {k for k in dependencies if k[1].startswith("grant-")}
    if not required or required != reserved:
        raise ValueError("Match each grant approval to an exact grant- object, principal and operation")
    try:
        order = list(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError("Cyclic grant approval dependency") from exc
    depths = {}
    for key in order:
        depths[key] = max((depths[parent] + 1 for parent in dependencies[key]), default=0)
        if depths[key] > _MAX_DEPTH:
            raise ValueError("At most eight levels of grant approval dependencies")
    return order


def _parse_grant(edge, tokens, *, conditional):
    if not tokens:
        raise ValueError("Missing grant label")
    direct = tokens[0] == "付与"
    size = 7 if direct else 8
    requirement = {}
    if conditional and len(tokens) > size:
        requirement["approval_requirement"] = _grant_requirement(tokens[1], tokens[size:])
        tokens = tokens[:size]
    if tokens[0] not in ("付与", "委任") or len(tokens) != size:
        raise ValueError("Unsupported grant or delegation label")
    parent = None if direct else tokens[2]
    obj, operation, permissions, start, end = tokens[-5:]
    ids = [tokens[1], obj, operation, edge["source_id"], edge["target_id"]]
    if parent is not None:
        ids.append(parent)
    for value in ids:
        _identifier(value)
    rights = permissions.split(",")
    if len(set(rights)) != len(rights) or set(rights) - _RIGHTS.keys():
        raise ValueError("Use an explicit list of distinct supported rights")
    start, end = instant(start), instant(end)
    if start >= end:
        raise ValueError("Grant end must follow its start")
    return {"issuer_id": edge["source_id"], "actor_id": edge["target_id"], "parent_id": parent,
            "object_id": obj, "operation_id": operation, "rights": [_RIGHTS[k] for k in rights],
            "starts_at": utc(start), "ends_at": utc(end), "source": _source(edge), **requirement}


def grant_status(grant, at):
    if at < instant(grant["starts_at"]):
        return "not_started"
    if "withdrawal" in grant and at >= instant(grant["withdrawal"]["at"]):
        return "withdrawn"
    if at >= instant(grant["ends_at"]):
        return "expired"
    return "active"


def _chain_status(grants, chain, at, approvals):
    for key in chain:
        status = grant_status(grants[key], at)
        if status != "active":
            return status, key
        if "approval_requirement" in grants[key]:
            if approvals is None:
                raise ValueError("Conditional grants require a replayed approval history")
            check = approvals.check(key, at)
            if not check["allowed"]:
                return check["reason"], key
    return "active", None


def _chain(grants, leaf, issuer):
    chain = []
    actors = {issuer}
    key = leaf
    while key is not None:
        if key not in grants or len(chain) >= _MAX_DEPTH:
            raise ValueError("Unknown parent or delegation chain longer than eight grants")
        grant = grants[key]
        if grant["actor_id"] in actors:
            raise ValueError("Cyclic or self-issued authority")
        actors.add(grant["actor_id"])
        chain.append(key)
        key = grant["parent_id"]
    chain.reverse()
    root = grants[chain[0]]
    if root["issuer_id"] != issuer:
        raise ValueError("Direct grants must come from the pinned issuer")
    for left, right in zip(chain, chain[1:]):
        parent, child = grants[left], grants[right]
        if (parent["actor_id"] != child["issuer_id"] or "delegate" not in parent["rights"]
                or parent["object_id"] != child["object_id"] or parent["operation_id"] != child["operation_id"]
                or set(child["rights"]) - set(parent["rights"])
                or instant(child["starts_at"]) < instant(parent["starts_at"])
                or instant(child["ends_at"]) > instant(parent["ends_at"])):
            raise ValueError("Delegation must stay within the issuing grant and its scope")
    # An upstream withdrawal can precede a later subdelegation even if
    # the immediate parent still appears current in isolation.
    if any(grant_status(grants[k], instant(grants[leaf]["starts_at"])) != "active" for k in chain[:-1]):
        raise ValueError("Cannot delegate after withdrawal")
    return chain


def compile_authority(config, graph):
    """Only an issue-free, explicitly pinned, literal grant diagram is interpreted."""
    if graph["issues"] or not 1 <= len(graph["edges"]) <= 2 * _MAX_GRANTS:
        raise ValueError("Use a complete authority diagram with at most 256 arrows")
    grants, withdrawals, lines = {}, [], set()
    for edge in graph["edges"]:
        line = edge["anchor"]["line"]
        if "claim_id" not in edge or not edge["label"] or line in lines:
            raise ValueError("Use one source-authored authority arrow per line")
        lines.add(line)
        tokens = edge["label"].split()
        if tokens and tokens[0] == "撤回" and len(tokens) == 3:
            withdrawals.append((edge, tokens[1], instant(tokens[2])))
            continue
        grant = _parse_grant(edge, tokens, conditional=config.get("grant_approvals") is True)
        if tokens[1] in grants or len(grants) >= _MAX_GRANTS:
            raise ValueError("Use up to 128 unique grant IDs")
        grants[tokens[1]] = grant
    for edge, key, at in withdrawals:
        grant = grants.get(key)
        if (not grant or "withdrawal" in grant or grant["issuer_id"] != edge["source_id"]
                or grant["actor_id"] != edge["target_id"] or grant_status(grant, at) != "active"):
            raise ValueError("Withdrawal must match one active grant and its original endpoints")
        grant["withdrawal"] = {"at": utc(at), "source": _source(edge)}
    for key, grant in grants.items():
        chain = _chain(grants, key, config["issuer_id"])
        grant["principal_id"] = grants[chain[0]]["actor_id"]
        grant["chain"] = chain
    if config.get("grant_approvals"):
        approval_order(grants)
    return {"active_snapshot_id": graph["active_snapshot_id"], "grants": grants}


def check_signer(grants, scope, signer, action, at, approvals=None):
    """Check one declared path without searching for substitute authority."""
    check = {"allowed": False, "right": _REQUIRED[action["action_kind"]], "chain": []}
    if signer is None:
        return {**check, "reason": "no_simulated_signer"}
    check.update(signer)
    constraints = action.get("source_constraints", {})
    for field in ("actor_id", *_SCOPE_KEYS):
        if field in constraints and constraints[field] != (signer if field == "actor_id" else scope)[field]:
            return {**check, "reason": "source_" + field.removesuffix("_id") + "_mismatch"}
    grant = grants.get(signer["grant_id"])
    if not grant:
        return {**check, "reason": "unknown_grant"}
    for field in ("actor_id", *_SCOPE_KEYS):
        expected = signer[field] if field == "actor_id" else scope[field]
        if grant[field] != expected:
            return {**check, "reason": field.removesuffix("_id") + "_mismatch"}
    check["chain"] = grant["chain"]
    if check["right"] not in grant["rights"]:
        return {**check, "reason": "right_missing"}
    status, failed = _chain_status(grants, grant["chain"], at, approvals)
    if failed is not None:
        return {**check, "reason": "grant_" + status, "failed_grant_id": failed}
    return {**check, "allowed": True, "reason": "authority_active"}


def guard_predecessors(events, index):
    """Follow only the same-scope decisions whose state an event guard actually read."""
    while index > 0 and events[index]["guard_at_event"]["derived"]:
        index -= 1
        while events[index]["action_kind"] == "permission":
            if index == 0:
                return
            index -= 1
        yield events[index]


def decision_excerpt(events, index, fields):
    """Keep the nearest prerequisite decisions without copying unrelated history."""
    result = {k: events[index][k] for k in fields}
    prior = [{k: event[k] for k in fields} for event in guard_predecessors(events, index)]
    if prior:
        result["guard_support"] = prior
    return result


def _related(scope, history):
    """An effective decision or a reason for absence, never an unrelated history."""
    result = {"scope": scope, "status": history.get("status", "empty"),
              "origin": history.get("origin"), "expires_at": history.get("expires_at")}
    if "decision_index" in history:
        fields = ("at", "signer", "action_kind", "rule_index", "edge_id", "authority_at_event", "guard_at_event")
        result["decision"] = decision_excerpt(history["events"], history["decision_index"], fields)
        result["authority_at_query"] = history["authority_at_query"]
    return result


def _consumer_check(spec, selected, histories, related):
    for field in ("principal_id", "operation_id"):
        if spec[field] != selected[field]:
            return {"allowed": False, "reason": field.removesuffix("_id") + "_mismatch"}
    if "requires" not in spec:
        return {"allowed": True, "reason": "scope_matches"}
    operator, = spec["requires"]
    terms = []
    for requirement in spec["requires"][operator]:
        scope = {"principal_id": requirement["principal_id"], "object_id": selected["object_id"],
                 "operation_id": requirement["operation_id"]}
        key = scope_key(scope)
        if key not in related:
            related[key] = len(related), _related(scope, histories.get(key, {}))
        index, audit = related[key]
        level = requirement["level"]
        passed = audit["status"] == "active" and (level == "effective" or audit["origin"] == "execution")
        terms.append({"approval_index": index, "level": level, "satisfied": passed})
    allowed = (all if operator == "all" else any)(term["satisfied"] for term in terms)
    return {"allowed": allowed, "reason": "dependencies_met" if allowed else "dependencies_not_met",
            "operator": operator, "terms": terms}


def _separate(check, actor, approvals):
    """Compare actual actors, including proxies. Under any, one independent signer suffices."""
    terms = []
    for term in check["terms"]:
        audit = approvals[term["approval_index"]]
        other = audit["decision"]["signer"]["actor_id"] if term["satisfied"] else None
        terms.append({**term, "actor_id": other, "level_met": term["satisfied"]})
    for term in terms:
        other = term["actor_id"]
        collision = other == actor or (check["operator"] == "all" and
                                       sum(t["actor_id"] == other for t in terms) > 1)
        term["satisfied"] = actor is not None and term["level_met"] and not collision
    allowed = (all if check["operator"] == "all" else any)(term["satisfied"] for term in terms)
    reason = check["reason"]
    if actor is None:
        reason = "primary_approval_required"
    elif check["allowed"] and not allowed:
        reason = "actor_not_independent"
    return {**check, "primary_actor_id": actor, "terms": terms, "allowed": allowed, "reason": reason}


def consumer_specs(policy):
    """Keep the stored binding intact when its requirement is source-derived."""
    specs = {b["edge_id"]: b["authorization"] for b in policy["bindings"] if "authorization" in b}
    specs.update({edge: item["authorization"] for edge, item in policy.get("source_requirements", {}).items()})
    return specs


def project_authority(policy, histories, signer, approvals=None):
    """Compute checks at entry and after a simulated change of actor on the walk."""
    graph = policy["authority_graph"]
    grants = graph["grants"]
    audit = policy["approval_history"]
    selected, at = audit["scope"], instant(audit["as_of"])
    used = {key for event in audit["events"] for key in event["authority_at_event"]["chain"]}
    checks, related = {}, {}
    consumers = consumer_specs(policy)
    for binding in policy["bindings"]:
        edge = binding["edge_id"]
        if edge in policy["source_actions"]:
            checks[edge] = check_signer(grants, selected, signer, policy["source_actions"][edge], at, approvals)
            used.update(checks[edge]["chain"])
        elif edge in consumers:
            checks[edge] = _consumer_check(consumers[edge], selected, histories, related)
    policy["related_approvals"] = [row for _, row in related.values()]
    post = {}
    for binding in policy["bindings"]:
        edge = binding["edge_id"]
        if not consumers.get(edge, {}).get("distinct_actors") or "terms" not in checks[edge]:
            continue
        # Every simulated action on this walk uses the same pinned signer.
        # A write can replace the actor without changing either Boolean.
        current = None
        if audit["status"] == "active":
            current = audit["events"][audit["decision_index"]]["signer"]["actor_id"]
        check = checks[edge]
        checks[edge] = _separate(check, current, policy["related_approvals"])
        if signer is not None:
            post[edge] = {flag: _separate(check, signer["actor_id"] if flag else None,
                                          policy["related_approvals"]) for flag in (True, False)}
    for row in policy["related_approvals"]:
        if "decision" in row:
            used.update(row["authority_at_query"]["chain"])
            for event in row["decision"].get("guard_support", ()):
                used.update(event["authority_at_event"]["chain"])
    graph["grants"] = _visible_grants(grants, used, at, approvals)
    return checks, post


def _visible_grants(grants, used, at, approvals):
    # Do not leak future withdrawals or unrelated grants into a scenario.
    visible = {}
    pending = set(used)
    while pending:
        key = pending.pop()
        if key in visible:
            continue
        grant = grants[key]
        status, failed = _chain_status(grants, grant["chain"], at, approvals)
        visible[key] = {**grant, "local_status": grant_status(grant, at), "chain_status": status}
        if failed is not None:
            visible[key]["failed_grant_id"] = failed
        if "approval_requirement" in grant:
            check = approvals.check(key, at)
            visible[key]["approval_check"] = check
            for term in check["terms"]:
                for field in ("decision", "changed_by"):
                    if field in term:
                        for event in (term[field], *term[field].get("guard_support", ())):
                            pending.update(event["authority_at_event"]["chain"])
        if "withdrawal" in grant and instant(grant["withdrawal"]["at"]) > at:
            del visible[key]["withdrawal"]
    return dict(sorted(visible.items()))


def _dependency_paths(grants, root, at, approvals):
    """One shortest provenance path per issued grant, including surviving alternatives."""
    if approvals is None or root not in grants:
        raise ValueError("Select an existing grant in a grant approval policy")
    if instant(grants[root]["starts_at"]) > at:
        return {}
    downstream = defaultdict(list)
    for key, grant in sorted(grants.items()):
        start = instant(grant["starts_at"])
        if start > at or _chain_status(grants, grant["chain"], start, approvals)[1] is not None:
            continue
        if grant["parent_id"] is not None:
            downstream[grant["parent_id"]].append(key)
        if "approval_requirement" in grant:
            for term in approvals.check(key, start)["terms"]:
                if term["satisfied_at_issue"]:
                    downstream[term["decision"]["signer"]["grant_id"]].append(key)
    paths = {root: [root]}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child in downstream[parent]:
            if child not in paths:
                paths[child] = [*paths[parent], child]
                queue.append(child)
    return paths


def history_matches(policy, histories, as_of, *, actor_id, grant_id, approvals=None,
                    depends_on_grant_id=None, **filters):
    """Match event actors or any grant along their actual chain, preserving prior decisions."""
    for value in (actor_id, grant_id, depends_on_grant_id, *filters.values()):
        if value is not None:
            _identifier(value)
    at = instant(as_of)
    grants = policy["authority_graph"]["grants"]
    paths = None
    if depends_on_grant_id is not None:
        paths = _dependency_paths(grants, depends_on_grant_id, at, approvals)
    return _matched_decisions(policy, histories, at, approvals, paths, paths, actor_id, grant_id, filters)


def _matched_decisions(policy, histories, at, approvals, paths, selected, actor_id, grant_id, filters):
    grants = policy["authority_graph"]["grants"]
    used, hits = set(), []
    arrow = {k: policy["graph"][k] for k in ("collection", "name", "snapshot_id")}
    for audit in histories.values():
        for index, event in enumerate(audit["events"]):
            if any(v is not None and event["scope"][k] != v for k, v in filters.items()):
                continue
            if actor_id is not None and event["signer"]["actor_id"] != actor_id:
                continue
            chain = event["authority_at_event"]["chain"]
            if grant_id is not None and grant_id not in chain:
                continue
            if selected is not None and event["signer"]["grant_id"] not in selected:
                continue
            used.update(chain)
            action = policy["source_actions"][event["edge_id"]]
            effect = audit["status"] if index == audit.get("decision_index") else "superseded"
            if event["action_kind"] == "permission":
                effect = "permission_only"
            now = check_signer(grants, event["scope"], event["signer"], action, at, approvals)
            hits.append({**event, "effect": effect, "authority_at_query": now,
                         "rule_reference": policy["rules"][event["rule_index"]]["reference"],
                         "arrow_reference": {**arrow, "kind": "claim", "id": event["edge_id"]}})
    hits.sort(key=lambda item: (instant(item["at"]), scope_key(item["scope"])))
    result = {"hits": hits, "total": len(hits), "active": sum(h["effect"] == "active" for h in hits)}
    if paths is not None:
        if any(v is not None for v in (actor_id, grant_id, *filters.values())):
            paths = {k: path for k, path in paths.items() if k in used}
            selected = {key for path in paths.values() for key in path}
        # Comparisons can include grants reachable only in the other view.
        for key in selected:
            used.update(grants[key]["chain"])
        result["dependency_paths"] = paths
    if approvals is not None:
        result["rule_references"] = [rule["reference"] for rule in policy["rules"]]
        result["workflow"] = policy["graph"]
    return {**result, "grants": _visible_grants(grants, used, at, approvals)}


def with_revocation_impact(policy, as_of, root, histories, approvals, omitted, others, control):
    """Compare the same set of signers on both sides, while retaining each side's paths."""
    grants, at = policy["authority_graph"]["grants"], instant(as_of)
    actual = _dependency_paths(grants, root, at, approvals)
    potential = _dependency_paths(grants, root, at, control)
    paths = {**potential, **actual}
    observed = _matched_decisions(policy, histories, at, approvals, actual, paths, None, None, {})
    alternative = _matched_decisions(policy, others, at, control, potential, paths, None, None, {})
    # Include the original signer even if the cancellation coincides with
    # issuance and the observed gate now names only the cancellation.
    used = set(alternative["grants"])
    used.update(omitted["authority_at_event"]["chain"])
    current = observed["grants"] | _visible_grants(grants, used, at, approvals)
    changes = []
    for key, path in sorted(paths.items(), key=lambda item: (len(item[1]), item[0])):
        before = alternative["grants"][key]["chain_status"]
        after = current[key]["chain_status"]
        changes.append({"grant_id": key, "path": path, "without_revocation": before,
                        "observed": after, "lost": before == "active" and after != "active"})
    other = {(scope_key(hit["scope"]), hit["at"]): hit["effect"] for hit in alternative["hits"]}
    decisions = []
    for i, hit in enumerate(observed["hits"]):
        if hit["action_kind"] not in ("execution", "deemed"):
            continue
        before = other[scope_key(hit["scope"]), hit["at"]]
        after = hit["effect"]
        decisions.append({"hit_index": i, "without_revocation": before, "observed": after,
                          "lost": before == "active" and after != "active"})
    impact = {"comparison": "same_instant_without_one_revocation", "grant_id": root,
              "revocation": omitted, "approval_without_revocation": alternative["grants"][root]["approval_check"],
              "grants": changes, "decisions": decisions, "lost_grants": sum(g["lost"] for g in changes),
              "lost_decisions": sum(d["lost"] for d in decisions)}
    return {**observed, "grants": dict(sorted(current.items())), "revocation_impact": impact}
