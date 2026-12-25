"""Read a saved answer and its original citation evidence without a model."""

import hashlib
import json
from pathlib import Path
import re

from .local_ontology import read_ontology_source
from .ontology_response import citation_catalog, source_scope
from .relation_semantics import PROFILES
from .rule_passages import passages as rule_passages
from .tables import canonical_json


_ITEM_EVIDENCE_PROFILES = {profile for version, profile in PROFILES.items() if version >= 3}


def _term_axiom_records(term_id, value):
    """Select only original units cited by declarations having this term as an endpoint."""
    declarations = {
        axiom["id"]: axiom["evidence"]
        for axiom in value.get("axioms", [])
        if term_id in (axiom["left"], axiom["right"]) and axiom.get("evidence")
    }
    bindings = {}
    for citation in value.get("axiom_citations", []):
        axiom_id, node_id = citation["axiom_id"], citation["node_id"]
        if axiom_id not in declarations:
            continue
        position = citation["position"]
        if not 0 <= position < len(declarations[axiom_id]) or declarations[axiom_id][position] != node_id:
            raise ValueError("Axiom citation differs from its ordered declaration")
        key = (citation["source_package_id"], node_id)
        bindings.setdefault(key, set()).add(axiom_id)
    records = []
    for source in value.get("axiom_source_records", []):
        key = (source["record"]["package_id"], source["node_id"])
        if key in bindings:
            records.append({**source, "axiom_ids": sorted(bindings[key])})
    return records


def _bound_records(reference, value):
    if reference["kind"] == "term":
        return _term_axiom_records(reference["id"], value)
    if reference["kind"] != "claim":
        return []
    claim = next(c for c in value["claims"] if c["id"] == reference["id"])
    bound = set(claim["evidence"])
    return [source for source in value["source_records"] if source["node_id"] in bound]


def _passage_records(records, value):
    # Typed overlays can cite an inventory item directly in a claim or declaration.
    return [source for source in records if source["table"] == "evidence" or (
        source["table"] == "items" and ("axiom_ids" in source or value.get("profile") in _ITEM_EVIDENCE_PROFILES)
    )]


def _passages(records, context):
    pages = {
        (row["package_id"], row["unit_id"]): int(row["value_text"])
        for row in context.get("locations", [])
        if row["path"] == "/page" and row["value_type"] == "integer"
    }
    sheets = {(loc["package_id"], loc["unit_id"]): loc["value_text"]
              for loc in context.get("locations", []) if loc["path"] == "/sheet_name" and loc["value_type"] == "string"}
    passages = []
    for source in records:
        row = source["record"]
        passage = {
            "node_id": source["node_id"],
            "package_id": row["package_id"],
            "source_name": row["source_name"],
        }
        if "axiom_ids" in source:
            passage["axiom_ids"] = source["axiom_ids"]
        if "image_sha256" in row:
            passage.update(
                source_sha256=row["image_sha256"],
                reading_status=row["reading_status"],
                location={
                    "page_label": row["page_label"],
                    "box": {key: row[key] for key in ("x0", "y0", "x1", "y1")},
                },
                text=row["label"],
            )
            if source["table"] == "items":
                passage["item_id"] = row["item_id"]
            else:
                passage["unit_order"] = row["evidence_order"]
        else:
            location = {
                key: row[key]
                for key in ("line_start", "line_end", "paragraph", "slide")
                if row.get(key) is not None
            }
            page = pages.get((row["package_id"], row["unit_id"]))
            if page is not None:
                location["page"] = page
            if row.get("source_kind") == "xlsx":
                sheet = sheets.get((row["package_id"], row["unit_id"]))
                if sheet is not None:
                    location.update(sheet=sheet, row=row["row_index"])
            passage.update(
                source_sha256=row["source_sha256"],
                unit_order=row["unit_order"],
                grounding=row["grounding"],
                location=location,
                text=row["text"],
            )
        passages.append(passage)
    return sorted(passages, key=lambda p: (p["package_id"], p.get("unit_order", 0), p.get("item_id", "")))


def inspected_passages(inspection):
    """Return the same original text for a live turn and offline citation readback."""
    ref, value = inspection["reference"], inspection["value"]
    records = _passage_records(_bound_records(ref, value), value)
    original = _passages(records, value.get("source_context", {}))
    focus = inspection.get("route_focus")
    if focus is None:
        return original
    if "line" in focus:
        selected = [p for p in original if p["location"].get("line_start") == focus["line"]]
        if len(selected) != 1:
            raise ValueError("Route arrow does not resolve to one bound source line")
        return selected
    # Select the target AND every associated condition, scope, exception
    # and subject. Never quote a whole neighbouring article as this rule.
    rule = value.get("grounded_rule", {})
    if rule.get("claim_id") != ref["id"]:
        raise ValueError("Missing grounded rule for route inspection")
    elements = [rule["target"], *rule["subjects"], *rule["details"], *rule["qualifiers"], *rule.get("scope", [])]
    needed = {(part["source_span"]["node_id"], part["passage"]) for part in elements}
    selected = []
    by_node = {r["node_id"]: r for r in records}
    for page in original:
        node = page["node_id"]
        record = by_node[node]
        for block in rule_passages(record["record"], record["table"]):
            if (node, block.id) not in needed:
                continue
            needed.remove((node, block.id))
            selected.append({**page, "text": block.text, "location": {
                **page["location"], "passage": block.id, **block.location,
            }})
    if needed or not selected:
        raise ValueError("Incomplete source coverage for route rule")
    return selected


def _verify_route_proofs(root, identities):
    saved = json.loads((root / "route-proofs.json").read_bytes())
    if type(saved) is not dict or saved.keys() != identities.keys():
        raise ValueError("Saved route proofs have changed")
    for name, proof in saved.items():
        if type(proof) is not dict:
            raise ValueError("Saved route proofs have changed")
        identity = proof.pop("proof_id", None)
        if identity != identities[name] or hashlib.sha256(canonical_json(proof)).hexdigest() != identity:
            raise ValueError("Saved route proofs have changed")


def _numbered_citations(receipt):
    entries = []
    seen = set()
    for role, key in (
        ("primary", "linked_citations"),
        ("supplemental", "supplemental_citations"),
    ):
        for ref in receipt.get(key, []):
            identity = (role, canonical_json(ref))
            if identity in seen:
                continue
            seen.add(identity)
            entries.append({"number": len(entries) + 1, "role": role, "reference": ref})
    return entries


def read_ontology_answer(run, *, citation=None, database=None, source_out=None):
    """Read saved inspection text, or export one exact archived source to a new file."""
    root = Path(run).expanduser().resolve()
    if source_out is not None and (citation is None or database is None):
        raise ValueError("Export requires a citation number and a database")
    receipt = json.loads((root / "receipt.json").read_bytes())
    if receipt.get("version") != 1:
        raise ValueError("Unsupported answer receipt version")
    if "route_proofs" in receipt:
        _verify_route_proofs(root, receipt["route_proofs"])
    entries = _numbered_citations(receipt)
    if citation is not None:
        if type(citation) is not int or not 1 <= citation <= len(entries):
            raise ValueError("Citation number is outside this answer")
        entries = [entries[citation - 1]]
    if entries or "route_proofs" in receipt:
        data = (root / "inspections.json").read_bytes()
        expected = receipt.get("inspections_sha256")
        if (expected is not None or "route_proofs" in receipt) and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Saved citation inspections have changed")
        inspections = {canonical_json(v["reference"]): v for v in json.loads(data)}
        for entry in entries:
            ref = entry["reference"]
            inspection = inspections[canonical_json(ref)]
            value = inspection["value"]
            entry["passages"] = inspected_passages(inspection)
            if ref["kind"] == "claim" and "grounded_rule" in value:
                entry["grounded_rule"] = value["grounded_rule"]
    result = {**receipt, "run": str(root), "citations": entries}
    if source_out is not None:
        ref = entries[0]["reference"]
        value = inspections[canonical_json(ref)]["value"]
        records = _bound_records(ref, value)
        # Explicit evidence anchors identify the quoted source when available.
        evidence = _passage_records(records, value)
        rows = (source["record"] for source in (evidence or records))
        packages = {
            (row["package_id"], row.get("source_sha256", row.get("image_sha256")))
            for row in rows
        }
        if len(packages) != 1:
            raise ValueError("This citation does not identify one original source")
        package, expected = next(iter(packages))
        original = read_ontology_source(
            database, **source_scope(ref), package_id=package
        )
        if original["sha256"] != expected:
            raise ValueError("Archived source differs from the saved citation")
        target = Path(source_out).expanduser().absolute()
        with target.open("xb") as stream:
            stream.write(original.pop("data"))
        result["exported_source"] = {**original, "path": str(target)}
    return result


def _location(location):
    if "sheet" in location:
        return f"sheet {location['sheet']}, row {location['row']}"
    if "page" in location:
        markers = location.get("markers", [])
        return f"page {location['page']}" + (" · " + " ".join(markers) if markers else "")
    if "page_label" in location:
        return f"image page {location['page_label']}"
    if "line_start" in location:
        first = location["line_start"]
        last = location.get("line_end", first)
        return f"line {first}" if first == last else f"lines {first}–{last}"
    for key in ("paragraph", "slide"):
        if key in location:
            return f"{key} {location[key]}"
    return "saved passage"


def format_ontology_answer(result, *, full_passages=False):
    """Print answer text first, with compact, stable citation numbers."""
    lines = []
    if result.get("answer", {}).get("text"):
        numbers = {
            next(iter(citation_catalog([entry]))): entry["number"]
            for entry in _numbered_citations(result)
        }

        def replace_handle(match):
            number = numbers.get(match[1])
            return f"[{number}]" if number is not None else match[0]

        lines.append(
            re.sub(
                r"\[(ref_[0-9a-f]{64})\]",
                replace_handle,
                result["answer"]["text"].strip(),
            )
        )
    else:
        lines.append(
            "Ready to ask."
            if result["status"] == "prepared"
            else "No answer was returned."
        )
    if result["status"] != "complete":
        text = result.get("reason", result["status"])
        lines.append(f"Status: {text}")
    if result.get("reason") == "target_unavailable":
        lines.append(
            "Check the exact document names in the selected collection with ontology list."
        )
    if result.get("reason") == "wal_snapshot_unavailable":
        lines.append("Use --snapshot-mode copy or select a local WAL database with a supported SQLite version.")
    if result.get("reason") == "target_limit":
        lines.append(f"Choose up to {result['max_targets']} target documents per question.")
    if result.get("reason") == "credential_unavailable":
        lines.append("Set OPENAI_API_KEY to execute the question.")
    for issue in result.get("citation_issues", []):
        if issue["code"] == "target_source_not_cited":
            lines.append(f"Missing target citation: {issue['source']['name']}")
    if result.get("provider_request_id"):
        lines.append(f"Provider request ID: {result['provider_request_id']}")
    if result["status"] == "prepared":
        lines.append(
            f"Model: {result['model']} (up to {result['max_model_calls']} calls)"
        )
        for source in result["target_sources"]:
            lines.append(f"Target: {source['name']} @ {source['snapshot_id'][:12]}")
    for citation in result.get("citations", []):
        ref, passages = citation["reference"], citation["passages"]
        title = (
            f"[{citation['number']}] {citation['role'].capitalize()} · {ref['name']}"
        )
        lines.append(f"\n{title} @ {ref['snapshot_id'][:12]} · {ref['id']}")
        if not passages:
            lines.append("  No direct text passage in the saved citation.")
        source_packages = {}
        if ref["kind"] == "term" and len({p["package_id"] for p in passages}) > 1:
            for passage in passages:
                source_packages.setdefault(passage["source_name"], set()).add(passage["package_id"])
        for passage in passages:
            text, where = passage["text"].strip(), _location(passage["location"])
            if source_packages:
                source = passage["source_name"]
                if len(source_packages[source]) > 1:
                    source += f" ({passage['package_id']})"
                where = f"{source} · {where}"
            if not full_passages and len(text) > 240:
                text = text[:240] + "…"
            if passage.get("grounding") == "ocr_unverified":
                where += " (saved OCR reading)"
            if passage.get("reading_status") == "model_proposed_unverified":
                where += " (saved unverified image reading)"
            elif passage.get("reading_status") == "model_proposed_needs_review":
                where += " (saved image reading needs review)"
            if "axiom_ids" in passage:
                where += " (axioms: " + ", ".join(passage["axiom_ids"]) + ")"
            lines.append(f"  {where}: {text}")
    if result.get("exported_source"):
        lines.append(f"\nOriginal source: {result['exported_source']['path']}")
    if result.get("run"):
        lines.append(f"\nSaved answer: {result['run']}")
    text = "\n".join(lines)
    return "".join(c for c in text if c.isprintable() or c in "\n\t")
