"""Run a source-scoped question through the explicit OpenAI CLI path."""

from contextlib import nullcontext
import hashlib
import json
import os
import sqlite3
from pathlib import Path
import uuid

import httpx

from .knowledge_store import atomic_json
from .local_ontology import pin_ontology_targets
from .ontology_question import (
    _question_snapshot,
    _question_tools,
    _WalSnapshotUnavailable,
    answer_ontology_question,
    question_response,
)
from .ontology_proof_labels import expand_labels, provider_labels
from .ontology_route_tools import validate_route_scenarios
from .semantic_proposal_runtime import RESPONSES_URL
from .tables import canonical_json

MODEL = "gpt-6-luna"
MAX_INSPECTIONS = 12
MAX_TOOL_CALLS = 24
MAX_WIRE_RESPONSE_BYTES = 8 * 1024 * 1024
TOKEN_FIELDS = ("input_tokens", "output_tokens")


def _read_response(response, prefix):
    body = bytearray()
    for chunk in response.iter_bytes(chunk_size=65536):
        if len(body) + len(chunk) > MAX_WIRE_RESPONSE_BYTES:
            body.extend(chunk[: MAX_WIRE_RESPONSE_BYTES - len(body)])
            prefix.with_suffix(".response.partial").write_bytes(body)
            raise ValueError("Response exceeds the local read limit")
        body.extend(chunk)
    prefix.with_suffix(".response.json").write_bytes(body)
    return json.loads(body)


def _provider_usage(raw):
    usage = raw.get("usage")
    if isinstance(usage, dict) and all(
        type(usage.get(k)) is int and usage[k] >= 0 for k in TOKEN_FIELDS
    ):
        return {k: usage[k] for k in TOKEN_FIELDS}
    return None


def _call_openai(request, client, secret, root, calls):
    prefix = root / f"wire-{len(calls):02d}"
    labels = provider_labels(request)
    wire = {
        "model": MODEL,
        "store": False,
        "reasoning": {"effort": "medium"},
        "max_output_tokens": 6000,
        "text": {"format": {"type": "json_object"}},
        "input": [
            {
                "role": "system",
                "content": request["guidance"]
                + " Respond with one JSON object. Copy supplemental handles from supplemental_catalog."
                " The host reads only your final message for this turn. To request tools, put actions and "
                "answer=null in that final message and end the turn. The host will supply results in a new "
                "request. Commentary cannot execute actions.",
            },
            {"role": "user", "content": canonical_json(request).decode("utf-8")},
        ],
    }
    body = canonical_json(wire)
    prefix.with_suffix(".request.json").write_bytes(body)
    event = {"client_request_id": "sr-ask-" + uuid.uuid4().hex, "usage": None}
    calls.append(event)
    trace = root / "provider-calls.json"
    atomic_json(trace, calls)
    try:
        with client.stream(
            "POST",
            RESPONSES_URL,
            content=body,
            headers={
                "Authorization": "Bearer " + secret,
                "Content-Type": "application/json",
                "X-Client-Request-Id": event["client_request_id"],
            },
        ) as response:
            event["http_status"] = response.status_code
            event["request_id"] = response.headers.get("x-request-id")
            try:
                raw = _read_response(response, prefix)
            except json.JSONDecodeError:
                if response.status_code == 200:
                    raise
                raw = {}
        event["usage"] = _provider_usage(raw)
        event["returned_model"] = raw.get("model")
        error = raw.get("error") or {}
        filtered = (raw.get("incomplete_details") or {}).get(
            "reason"
        ) == "content_filter"
        refused = any(
            part.get("type") == "refusal"
            for item in raw.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
        )
        if (
            filtered
            or refused
            or error.get("code")
            in {
                "invalid_prompt",
                "content_policy_violation",
                "moderation_blocked",
            }
        ):
            event["reason"] = "provider_refusal"
            raise ValueError("Provider declined the question")
        if event["http_status"] != 200 or error:
            event["reason"] = {
                401: "provider_authentication_failed",
                403: "provider_access_denied",
                429: "provider_rate_limited",
            }.get(event["http_status"], "provider_request_failed")
            raise ValueError("Provider request failed")
        if raw.get("model") != MODEL:
            event["reason"] = "provider_model_mismatch"
            raise ValueError("Provider returned a different model")
        if raw.get("status") == "incomplete":
            event["reason"] = "provider_incomplete"
            raise ValueError("Provider response is incomplete")
        return expand_labels(question_response(raw), labels, event)
    except httpx.RequestError:
        event["reason"] = "provider_connection_failed"
        raise
    except (ValueError, TypeError, AttributeError, KeyError):
        event.setdefault("reason", "invalid_provider_response")
        raise
    finally:
        atomic_json(trace, calls)


def ask_ontology(
    database,
    *,
    collection,
    targets,
    question,
    destination,
    execute=False,
    max_rounds=6,
    max_inspections=MAX_INSPECTIONS,
    snapshot_mode="copy",
    include_graphs=False,
    route_scenarios=None,
    api_key=None,
    transport=None,
):
    """Preview or ask against an immutable view of a single collection."""
    if not isinstance(question, str) or not question.strip() or len(question) > 8192:
        raise ValueError("Use a nonempty question up to 8192 characters")
    if type(max_rounds) is not int or not 1 <= max_rounds <= 32:
        raise ValueError("Use one to 32 model rounds")
    if type(max_inspections) is not int or not 1 <= max_inspections <= MAX_TOOL_CALLS:
        raise ValueError(f"Use one to {MAX_TOOL_CALLS} inspections within the shared tool budget")
    if type(include_graphs) is not bool:
        raise ValueError("Use a boolean to enable diagram navigation")
    if snapshot_mode not in ("copy", "wal"):
        raise ValueError("Use copy or wal snapshot mode")
    route_scenarios = validate_route_scenarios(
        route_scenarios, collections=(collection,), include_graphs=include_graphs
    )
    targets = tuple(targets)
    # Deeper proofs may need more claims from the same few documents.
    # This does not widen the document scope or the total call budget.
    target_limit = min(MAX_INSPECTIONS, max_inspections)
    if len(targets) > target_limit:
        return {
            "status": "failed",
            "reason": "target_limit",
            "model_calls": 0,
            "max_targets": target_limit,
        }
    if not execute:
        # Named routes and targets must refer to the same pinned view.
        snapshot = (
            _question_snapshot(Path(database).expanduser().resolve(), snapshot_mode)
            if route_scenarios or snapshot_mode == "wal" else nullcontext((database, None))
        )
        try:
            with snapshot as (read_database, connect):
                scopes = pin_ontology_targets(
                    read_database, collection=collection, names=targets, _connect=connect
                )
                if route_scenarios:
                    try:
                        _question_tools(read_database, connect, (collection,), include_graphs, route_scenarios)
                    except ValueError:
                        return {"status": "failed", "reason": "scenario_unavailable", "model_calls": 0}
        except _WalSnapshotUnavailable:
            return {"status": "failed", "reason": "wal_snapshot_unavailable", "model_calls": 0}
        except (ValueError, sqlite3.Error):
            return {
                "status": "failed",
                "reason": "target_unavailable",
                "model_calls": 0,
            }
        return {
            "status": "prepared",
            "model": MODEL,
            "model_calls": 0,
            "max_model_calls": max_rounds,
            **({"max_inspections": max_inspections} if max_inspections != MAX_INSPECTIONS else {}),
            "target_sources": scopes,
            **({"route_scenarios": sorted(route_scenarios)} if route_scenarios else {}),
            **({"include_graphs": True} if include_graphs else {}),
            **({"snapshot_mode": "wal"} if snapshot_mode == "wal" else {}),
        }
    secret = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if not isinstance(secret, str) or not secret.strip():
        return {
            "status": "failed",
            "reason": "credential_unavailable",
            "model_calls": 0,
        }
    root = Path(destination).expanduser().resolve()
    calls = []
    with httpx.Client(
        timeout=180, follow_redirects=False, transport=transport
    ) as client:
        receipt = answer_ontology_question(
            database,
            collections=(collection,),
            question=question,
            target_names=targets,
            destination=root,
            max_rounds=max_rounds,
            max_tool_calls=MAX_TOOL_CALLS,
            max_inspections=max_inspections,
            snapshot_mode=snapshot_mode,
            include_graphs=include_graphs,
            route_scenarios=route_scenarios,
            complete=lambda request: _call_openai(request, client, secret, root, calls),
        )
    known = {
        k: sum(event["usage"][k] for event in calls if event["usage"] is not None)
        for k in TOKEN_FIELDS
    }
    unknown = sum(event["usage"] is None for event in calls)
    receipt.update(
        model=MODEL,
        known_usage=known,
        calls_with_unknown_usage=unknown,
        usage=known if calls and not unknown else None,
        inspections_sha256=hashlib.sha256(
            (root / "inspections.json").read_bytes()
        ).hexdigest(),
    )
    if calls and calls[-1].get("unlinked_inline_labels") and "answer" in receipt:
        receipt.update(status="needs_review", evidence_status="unlinked")
        receipt["citation_issues"].extend({"code": "unlinked_inline_label", "citation": label}
                                           for label in calls[-1]["unlinked_inline_labels"])
    if calls and calls[-1].get("reason"):
        receipt["reason"] = calls[-1]["reason"]
        if calls[-1].get("request_id"):
            receipt["provider_request_id"] = calls[-1]["request_id"]
    atomic_json(root / "receipt.json", receipt)
    return receipt
