"""Question-local route proof addresses. Only exact inspected claims earn citations."""

from collections import Counter

from .ontology_answer import inspected_passages
from .ontology_response import MAX_ACTIONS_PER_TURN, citation_catalog
from .tables import canonical_json

EVIDENCE_TOOL = "inspect_route_evidence"
PROOF_GUIDANCE = (
    " For proof scenarios start with evaluate_ontology_route for each named scenario in one batch. "
    "Treat the proof as a host simulation, not a quotation or real authorization. Read approval, trace and "
    "route_state, then impact.without_revocation at the SAME instant. Loss means active without that "
    "cancellation and inactive with it. Counts alone do not determine a route. Never traverse a witness. "
    "Name the exact cancellation.actor_id, acting_for, approval_object_id and operation_id. It cancels "
    "that principal's approval for the grant. Do NOT conflate it with directly withdrawing the grant "
    "or the business object covered by the grant. History events have NO document of their own. "
    "Only explicit ledger_withdrawals have withdrawal codes. The event arrow and rule explain the action. "
    "Grant rows are [parent_id,actor_id,grant_details index]. A missing parent means the issuer. "
    "Follow parent_id plus approval_links from each dependent back to the compared root. "
    "An at_issue gate can survive later changes. The decision_dependency at_event can preserve "
    "a decision despite a lapsed grant. An inactive term can still satisfy an at_issue gate. "
    "Use inspect_route_evidence on just the decisive lines including one per target. "
    "next_inspections suggests a batch of distinct, unopened arguments. Prefer these if relevant. "
    "You can choose another grant:<id>, arrow or rule code in the proof. Do not repeat calls. "
    "Cite only issued handles. Distinguish simulated history and calculations from inspected text, "
    "state which steps you did not open, and finish when you have the requested support."
)
RESTORATION_GUIDANCE = (
    " For restoration questions first call ONLY evaluate_ontology_route once per requested scenario in one batch. "
    "These are pinned. No preliminary document search or graph discovery is needed. "
    "The evaluated route starts at source_id and ends at target_id. Keep earlier actions in history separate. "
    "Read the observed approval and trace. Only reachable is traversable. A witness is hypothetical. "
    "In restoration.historical the unit is one omitted approval cancellation at the same cutoff. "
    "Each candidate key is an observed event. Even for zero changes name its signer.actor_id acting for scope.principal_id "
    "on scope.object_id and operation_id. via runs from the goal BACK through signing grants and "
    "conditional grants. Follow grants[ID]=[parent,actor,details index] and gates to explain causality. "
    "An at_issue gate can survive a later loss. Only the original qualifying decision counts. "
    "Name cancellations as revocations of approval FOR an object. Never describe a prerequisite failure as "
    "revoking the grant itself. Only a distinct ledger_withdrawal identifies a direct withdrawal. "
    "Omitting a cancellation is a counterfactual. Never prescribe deleting records. "
    "The separate forward search retains all events and tests ONLY listed proposed approvals at its horizon. "
    "For grouped forward.candidates look up each signer's action index in forward.actions. "
    "Counts include every evaluated trial even when only a sample is displayed. Paths describe candidate discovery. "
    "A later approval cannot stand in for an earlier prerequisite. prefix_gates uses only observed history "
    "at the horizon. Cite individual trial outcomes only from displayed trials. If empty_set_trial is false, "
    "state that zero changes were not evaluated. Claim a minimum only for status minimum. no_solution is "
    "limited to the tested space. Do not turn limited or undetermined into a conclusion. "
    "History, proposals and replay results are simulations, never source text or real authorization. "
    "Use inspect_route_evidence on decisive grants, workflow arrows and rules, including one per target. "
    "Use next_inspections in batches as supplied. They already remove duplicates across shared documents. "
    "Cite issued handles only. State which parts were not opened. For operation counts use tool_usage.calls "
    "including repeat reads. Distinct inspections count unique pages only."
)


PLANNING_GUIDANCE = (
    " For a planned forward search compare the certified frontier, not just the fewest-change plans. "
    "Minimize changes, elapsed_us (divide by 60000000 for minutes), peak_minutes per actual actor, "
    "and impact_count of distinct declared targets. total_minutes is diagnostic. Report ties. "
    "An omitted optional cap imposes no extra limit. Explicitly missing required evidence leaves the "
    "decision undetermined. Elapsed time includes waiting, even for zero changes. "
    "Work, impact propagation, limits and any requires_any clauses are host assumptions, never original policy. "
    "Each requires_any group requires at least one of the listed proposal IDs. "
    "Only the offered time slots were compared. Both ready_at and as_of must pass, not every instant between. "
    "Pruned sets were not replayed. Zero checks means no trial was run. Never infer its outcome. "
    "If frontier_count exceeds the displayed rows disclose truncation. "
    "Keep candidates local to each scenario. The observed action is not necessarily the only permitted action."
)


def _compact_search(search):
    """Keep counts for all trials and examples of single changes. The proof retains every trial."""
    trials, plans = search["trials"], search["plans"]
    counts = Counter((len(t["changes"]), t["outcome"], t.get("reason")) for t in trials)
    rows = [{k: v for k, v in t.items() if k != "declaration_sha256"} for t in trials]
    if len(rows) > 16:
        rows = sorted(rows, key=lambda t: (bool(t["changes"]), t["outcome"] != "reachable", len(t["changes"])))[:16]
    visible = {**search, "trials": rows, "trials_shown": len(rows), "plans": plans[:16],
               "plan_count": len(plans), "checks": len(trials),
               "empty_set_trial": any(not t["changes"] for t in trials),
               "counts": [{"cost": cost, "outcome": outcome, "reason": reason, "count": n}
                          for (cost, outcome, reason), n in counts.items()]}
    if "frontier" in search:
        visible.update(frontier_count=len(search["frontier"]), frontier=search["frontier"][:16])
        for row in rows:
            if "ready_result" in row:
                row["ready_result"] = {k: v for k, v in row["ready_result"].items() if k != "declaration_sha256"}
    if search["operation"] == "append_approval":
        actions, indices, candidates = [], {}, {}
        for code, proposal in search["candidates"].items():
            action = {k: v for k, v in proposal.items() if k != "signer"}
            index = indices.setdefault(canonical_json(action), len(actions))
            if index == len(actions):
                actions.append(action)
            candidates[code] = {**proposal["signer"], "action": index}
        visible.update(actions=actions, candidates=candidates)
    return visible


def _gate(gate):
    terms = []
    for raw in gate["terms"]:
        term = dict(raw)
        # The referenced event already identifies its actor, right and grant.
        for field in ("authority_at_issue", "authority_at_query"):
            if field in raw:
                term[field] = {k: v for k, v in raw[field].items() if k in ("allowed", "reason", "failed_grant_id")}
        terms.append(term)
    return {**gate, "terms": terms}



def _compact(proof):
    """Factor equal grant details while preserving each actor, parent and failure."""
    visible = {k: v for k, v in proof.items() if k not in ("grants", "sources", "source_lines")}
    columns = ["parent_id", "actor_id", "details"]
    groups, grants, details = {}, {}, []
    for key, grant in proof["grants"].items():
        detail = {k: v for k, v in grant.items() if k not in ("parent_id", "actor_id", "issuer_id")}
        index = groups.setdefault(canonical_json(detail), len(groups))
        if index == len(details):
            details.append(detail)
        grants[key] = [grant["parent_id"], grant["actor_id"], index]
    visible.update(grant_columns=columns, grants=grants, grant_details=details)
    documents = {}
    for code, ref in proof["sources"].items():
        kind = code.split(":")[0]
        documents[code if kind == "rule" else kind] = {k: ref[k] for k in ("name", "snapshot_id")}
    visible["source_documents"] = documents
    visible["ledger_withdrawals"] = [key for key in proof["sources"] if key.startswith("withdrawal:")]
    visible["gates"] = {key: _gate(gate) for key, gate in proof["gates"].items()}
    visible["events"] = {key: {**event, "authority_at_event": {
        k: event["authority_at_event"][k] for k in ("allowed", "right")
    }} for key, event in proof["events"].items()}
    if "impact" in proof:
        impact = proof["impact"].copy()
        impact["approval_links"] = {key: prev for key, prev in impact.pop("predecessors").items()
                                    if proof["grants"][key]["parent_id"] != prev}
        impact["gate_without_revocation"] = _gate(impact["gate_without_revocation"])
        visible["impact"] = impact
    if "restoration" in proof:
        section = proof["restoration"].copy()
        for key in ("historical", "forward"):
            if key in section:
                section[key] = _compact_search(section[key])
        visible["restoration"] = section
    return visible


class ProofSession:
    """A route alias has meaning only in a previously delivered named proof."""

    def __init__(self, scenarios):
        self.names = sorted(name for name, spec in (scenarios or {}).items() if "proof" in spec)
        restoration = [name for name in self.names if "restoration" in scenarios[name]["proof"]]
        self.restoration_only = bool(restoration) and len(restoration) == len(scenarios)
        self.guidance = PROOF_GUIDANCE if len(restoration) < len(self.names) else ""
        if restoration:
            self.guidance += RESTORATION_GUIDANCE
            if any("planning" in scenarios[name]["proof"]["restoration"].get("forward", {}) for name in restoration):
                self.guidance += PLANNING_GUIDANCE
        self.proofs = {}
        self.focused = set()
        self.delivered = set()

    def guide_restoration(self, request, calls, inspections):
        """Make the two legal turn shapes explicit, including at evidence exhaustion."""
        contract = request["response_contract"]
        request["tool_usage"] = {"calls": calls, "distinct_inspections": inspections}
        answer = {"properties": {"actions": {"maxItems": 0}, "answer": {"type": "object"}}}
        options = [answer]
        if contract["allowed_actions_this_turn"] and request["remaining"]["rounds"] > 1:
            options.append({"properties": {"actions": {"minItems": 1}, "answer": {"type": "null"}}})
        contract["response_schema"]["oneOf"] = options
        request["guidance"] += (
            " Every final message must contain either a nonempty actions list or a complete answer object. "
            "Never send empty actions with a null answer."
        )
        if len(options) == 1:
            request["guidance"] += " Finish now with actions=[] and an answer object. Disclose any gaps."
        elif self.proofs and not request["next_inspections"]:
            request["guidance"] += (
                " No suggested inspections remain. Give the final answer now unless a specifically requested "
                "source is still missing. Unused calls need not be spent."
            )

    def definition(self):
        return {
            "name": EVIDENCE_TOOL,
            "description": "Open one original line or rule by its code from a previous route proof.",
            "input_schema": {
                "type": "object", "additionalProperties": False, "required": ["scenario", "source"],
                "properties": {"scenario": {"type": "string", "enum": self.names},
                               "source": {"type": "string", "maxLength": 80}},
            },
        }

    def remember(self, result):
        name = result["scenario"]
        proof = {k: v for k, v in result.items() if k not in ("scenario", "tool", "tool_contract_version", "guidance")}
        self.proofs[name] = proof
        return {**_compact(proof), "scenario": name}

    def next_inspections(self, inspections, remaining):
        """Interleave the scenarios. Deduplicate by the whole reference, never a local code."""
        seen = {canonical_json(item["reference"]) for item in inspections}
        schedule = []
        for name, proof in self.proofs.items():
            for priority, code in enumerate(proof["suggested_sources"]):
                schedule.append((priority, name, code, proof["sources"][code]))
        batch = []
        for _, name, code, ref in sorted(schedule):
            if len(batch) >= min(remaining, MAX_ACTIONS_PER_TURN):
                break
            identity = canonical_json(ref)
            if identity not in seen:
                batch.append({"scenario": name, "source": code})
                seen.add(identity)
        return batch

    def resolve(self, args):
        if (type(args) is not dict or set(args) != {"scenario", "source"}
                or any(type(v) is not str for v in args.values()) or args["scenario"] not in self.delivered):
            return None, None
        proof, code = self.proofs[args["scenario"]], args["source"]
        ref = proof["sources"].get(code)
        if ref is None:
            return None, None
        focus = {"proof_id": proof["proof_id"], **args}
        if code in proof["source_lines"]:
            focus["line"] = proof["source_lines"][code]
        return ref, focus

    @staticmethod
    def evidence(inspection):
        passages = inspected_passages(inspection)
        return {
            "status": "complete", "reference": inspection["reference"],
            "handle": next(iter(citation_catalog([inspection]))),
            "passages": [{k: p[k] for k in ("source_name", "source_sha256", "location", "text")} for p in passages],
        }
