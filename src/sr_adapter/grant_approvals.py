"""Replay the decisions that authorized particular grants, never a substitute.

Inputs are already validated histories in dependency order. A check returns
local terms and references to the signer chains, not a recursively duplicated
tree. The memo belongs to a single verified declaration and database read.
"""
from bisect import bisect_right

from .approval_authority import check_signer, decision_excerpt, scope_key
from .approval_time import instant


def decision_status(event, at, dependency, authority):
    """The same lifetime applies to a business decision and to a grant approval."""
    if event["action_kind"] == "revocation":
        return "revoked"
    if at >= instant(event["expires_at"]):
        return "expired"
    if dependency == "continuous" and not authority["allowed"]:
        return "authority_lapsed"
    return "active"


def _excerpt(events, index):
    return decision_excerpt(events, index, ("at", "signer", "action_kind", "edge_id", "rule_index",
                                           "guard_at_event", "authority_at_event", "expires_at"))


class GrantApprovals:
    def __init__(self, policy):
        self.grants = policy["authority_graph"]["grants"]
        self.actions = policy["source_actions"]
        self.dependency = policy["authority"]["dependency"]
        self._decisions = {}
        self._checks = {}

    def register(self, key, trail):
        decisions = [e for e in trail if e["action_kind"] != "permission"]
        self._decisions[key] = [instant(e["at"]) for e in decisions], decisions

    def _authority(self, event, at):
        return check_signer(self.grants, event["scope"], event["signer"],
                            self.actions[event["edge_id"]], at, self)

    def _term(self, term, start, at, continuous):
        times, events = self._decisions[scope_key(term["scope"])]
        index = bisect_right(times, start) - 1
        result = {**term, "satisfied_at_issue": False, "satisfied": False}
        if index < 0:
            return {**result, "status_at_issue": "empty", "status": "empty"}
        event = events[index]
        result["decision"] = _excerpt(events, index)
        auth = self._authority(event, start)
        result["authority_at_issue"] = auth
        status = decision_status(event, start, self.dependency, auth)
        # A simultaneous cancellation already applies. A simultaneous positive
        # event cannot establish the required *prior* decision.
        if status == "active" and times[index] == start:
            status = "not_prior"
        if status == "active" and term["level"] == "explicit" and event["action_kind"] != "execution":
            status = "not_explicit"
        # Qualification is immutable. A decision which never qualified can
        # still expire, lose authority or be explicitly cancelled later.
        result.update(status_at_issue=status, satisfied_at_issue=status == "active")
        # Preserve the first cancellation or replacement even after a later
        # reapproval. No future event is part of an earlier inspection.
        if index + 1 < len(times) and times[index + 1] <= at:
            change = events[index + 1]
            result["changed_by"] = _excerpt(events, index + 1)
            result["status"] = "revoked" if change["action_kind"] == "revocation" else "superseded"
        else:
            auth = self._authority(event, at)
            result["authority_at_query"] = auth
            result["status"] = decision_status(event, at, self.dependency, auth)
        result["satisfied"] = result["satisfied_at_issue"] and (not continuous or result["status"] == "active")
        return result

    def check(self, key, at):
        identity = key, at
        if identity not in self._checks:
            self._checks[identity] = self._check(self.grants[key], at)
        return self._checks[identity]

    def _check(self, grant, at):
        start = instant(grant["starts_at"])
        spec = grant["approval_requirement"]
        check = {"operator": spec["operator"], "dependency": spec["dependency"], "met_at_issue": False,
                 "allowed": False, "reason": "not_started", "terms": []}
        if at < start:
            return check
        terms = [self._term(term, start, at, spec["dependency"] == "continuous") for term in spec["terms"]]
        combine = all if spec["operator"] == "all" else any
        issued = combine(term["satisfied_at_issue"] for term in terms)
        allowed = combine(term["satisfied"] for term in terms)
        reason = "approval_met" if allowed else ("approval_lapsed" if issued else "not_approved")
        return {**check, "met_at_issue": issued, "allowed": allowed, "reason": reason, "terms": terms}
