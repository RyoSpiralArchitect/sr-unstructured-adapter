"""Explicit single-call CLI boundary for recovery proposals and offline imports."""
import os
from pathlib import Path

import httpx

from .knowledge import sha256
from .knowledge_store import atomic_json
from .ontology_json import loads
from .ontology_question import question_response
from .recovery_requirements import MODEL, requirement_request
from .requirement_archive import read_requirement_archive, write_requirement_archive
from .semantic_proposal_runtime import RESPONSES_URL
from .tables import canonical_json


def _fetch(root, wire, receipt, key, transport):
    if not isinstance(key, str) or not key.strip():
        raise ValueError("OpenAI API key unavailable")
    receipt.update(status="running", submitted_requests=1)
    atomic_json(root / "receipt.json", receipt)
    with httpx.Client(timeout=300, follow_redirects=False, transport=transport) as client:
        with client.stream("POST", RESPONSES_URL, content=wire,
                           headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}) as response:
            receipt["http_status"] = response.status_code
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                if len(data) + len(chunk) > 8 * 1024**2:
                    raise ValueError("Response exceeds 8 MiB")
                data.extend(chunk)
            if response.status_code != 200:
                raise ValueError("Unexpected provider response")
    receipt["response_sha256"] = sha256(data)
    (root / "response.json").write_bytes(data)
    raw = loads(data)
    if type(raw) is not dict or raw.get("model") != MODEL:
        raise ValueError("Unexpected model")
    usage = raw.get("usage")
    if isinstance(usage, dict):
        receipt["usage"] = {k: v for k, v in usage.items() if k in ("input_tokens", "output_tokens", "total_tokens")
                            and type(v) is int and v >= 0}
    return question_response(raw)


def propose_requirements(spec, destination, *, execute=False, answer=None, request_id=None,
                         api_key=None, transport=None):
    """Prepare by default. Import a pinned candidate offline or send a single explicit request."""
    request = requirement_request(spec)
    if (type(execute) is not bool or (answer is not None and execute)
            or (answer is None) != (request_id is None) or
            request_id is not None and request_id != request["request_id"]):
        raise ValueError("Choose execution or an offline answer with its corresponding request ID")
    root = Path(destination)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    wire = canonical_json(request["wire"])
    (root / "spec.json").write_bytes(canonical_json(spec))
    (root / "request.json").write_bytes(wire)
    receipt = {
        "status": "prepared", "model": MODEL, "source": "import" if answer is not None else "openai",
        "submitted_requests": 0, "automatic_retries": 0, "semantic_review": "pending",
        "request_id": request["request_id"], "wire_sha256": request["wire_sha256"],
    }
    atomic_json(root / "receipt.json", receipt)
    if not execute and answer is None:
        return receipt
    try:
        if execute:
            answer = _fetch(root, wire, receipt, api_key if api_key is not None else os.getenv("OPENAI_API_KEY"),
                            transport)
        data = canonical_json(answer)
        (root / "answer.json").write_bytes(data)
        receipt["answer_sha256"] = sha256(data)
        origin = {k: v for k, v in receipt.items() if k not in ("status", "semantic_review")}
        runs = {"extraction": {"spec": spec, "request_id": request["request_id"], "answer": answer,
                               "provenance": origin}}
        identifier = write_requirement_archive(root / "requirements.sqlite", runs)
        checked = read_requirement_archive(root / "requirements.sqlite", expected_id=identifier)["checked"]["extraction"]
        receipt.update(status="needs_review" if checked["issues"] else "complete", archive_id=identifier,
                       anchored=len(checked["claims"]), rejected=len(checked["issues"]), gaps=len(checked["gaps"]))
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__)
        atomic_json(root / "receipt.json", receipt)
        raise ValueError("Requirement extraction failed. Inspect the local receipt before another submission.") from exc
    atomic_json(root / "receipt.json", receipt)
    return receipt
