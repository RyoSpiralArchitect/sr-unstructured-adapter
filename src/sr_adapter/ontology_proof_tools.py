"""Question-local route proof addresses. Only exact inspected claims earn citations."""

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
    return visible


class ProofSession:
    """A route alias has meaning only in a previously delivered named proof."""

    def __init__(self, scenarios):
        self.names = sorted(name for name, spec in (scenarios or {}).items() if "proof" in spec)
        self.proofs = {}
        self.focused = set()
        self.delivered = set()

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
