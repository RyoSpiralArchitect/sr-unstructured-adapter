"""One raw source to local ontology memory; bounded, recorded model calls only.

All durable run inputs, requests, responses and receipts live in the same SQLite
file. Temporary portable bundles are removed after import or failure.
"""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx

from .knowledge import sha256
from .local_ontology import _collection, _name, _schema, _snapshot, import_ontology
from .narrative import NarrativeOntology, render_narrative, save_narrative
from .proposal_vocabulary import REGISTRY, STRICT, VocabularyConflict
from .relation_dataset_store import _hashes, _load_dataset, _save_snapshot, export_relation_dataset
from .relation_sources import csv_template, read_source
from .semantic_proposals import (INSTRUCTIONS_V2, MAX_RESPONSE_BYTES, OCR_VERSION, RAW_PROPOSAL_VERSIONS, STRUCTURAL_VERSION,
    UNIVERSAL_VERSION, ProposalConfig, proposal_instructions, proposal_request, proposal_schema, render_semantic_proposal)
from .tables import canonical_json
from .visual_relations import INVENTORY_VERSION, project_visual, visual_request

_RUN_SCHEMA = {
    "sro_ingestions": "CREATE TABLE sro_ingestions (run_id TEXT PRIMARY KEY NOT NULL, request_key TEXT NOT NULL, collection TEXT NOT NULL, name TEXT NOT NULL, receipt TEXT NOT NULL)",
    "sro_ingestion_files": "CREATE TABLE sro_ingestion_files (run_id TEXT NOT NULL, path TEXT NOT NULL, data BLOB NOT NULL, PRIMARY KEY (run_id, path))",
}



class _IngestionLedger:
    """Reuse a local handle only for POSIX databases using the default DELETE journal."""

    def __init__(self, database):
        self.database = database
        self._connection = None
        self._identity = None

    def _file_identity(self):
        try:
            stat = os.stat(self.database)
        except FileNotFoundError:
            return None
        return stat.st_dev, stat.st_ino

    def _current_connection(self):
        identity = self._file_identity()
        if self._connection is None or identity != self._identity:
            self.close()
            self._connection = sqlite3.connect(self.database, timeout=30)
            self._identity = identity or self._file_identity()
        return self._connection

    def _can_reuse(self, connection):
        if os.name == "nt":
            return False  # An open database cannot be replaced on Windows.
        # BEGIN IMMEDIATE refreshed this handle's view even if another writer
        # changed the journal mode since the preceding checkpoint. Release WAL
        # handles so old sidecars cannot be replayed over a subsequent restore.
        try:
            return connection.execute("PRAGMA main.journal_mode").fetchone() == ("delete",)
        except sqlite3.Error:
            return False  # The checkpoint is already committed.

    def _checkpoint(self, operation, *args):
        for attempt in range(2):
            connection = self._current_connection()
            reuse = False
            try:
                result = operation(connection, *args)
            except sqlite3.OperationalError as error:
                # Retry only a rolled-back local transaction if SQLite detected
                # a rename between the identity check and the write.
                error_name = getattr(error, "sqlite_errorname", None)
                moved = error_name == "SQLITE_READONLY_DBMOVED"
                if error_name is None:  # Python 3.10 has no extended SQLite error codes.
                    moved = str(error) == "attempt to write a readonly database" and self._file_identity() != self._identity
                if attempt or not moved or connection.in_transaction:
                    raise
            else:
                reuse = self._can_reuse(connection)
                return result
            finally:
                if not reuse:
                    self.close()

    def reserve(self, receipt, fingerprint, expected_snapshot, source_bytes=None):
        return self._checkpoint(_reserve_ingestion, receipt, fingerprint, expected_snapshot, source_bytes)

    def save(self, receipt, files=()):
        self._checkpoint(_save_run, receipt, tuple(files))

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None


def _runs(connection, *, create=False):
    for name, sql in _RUN_SCHEMA.items():
        actual = connection.execute("SELECT sql FROM sqlite_master WHERE name=?", (name,)).fetchone()
        if actual is None and create:
            connection.execute(sql)
        elif actual != (sql,):
            raise ValueError("Unsupported ontology ingestion ledger")


def _save_run(connection, receipt, files=()):
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        _runs(connection)
        for path, data in files:
            connection.execute("INSERT INTO sro_ingestion_files VALUES (?, ?, ?)", (receipt["run_id"], path, data))
        updated = connection.execute("UPDATE sro_ingestions SET receipt=? WHERE run_id=?",
                                     (canonical_json(receipt).decode(), receipt["run_id"]))
        if updated.rowcount != 1:
            raise ValueError("Ontology ingestion receipt disappeared")


def _validate_run_id(run_id):
    if not isinstance(run_id, str) or len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Use the run ID returned by ingestion")


def ontology_ingestion_status(database, run_id):
    _validate_run_id(run_id)
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection, connection:
        connection.execute("BEGIN")
        _runs(connection)
        row = connection.execute("SELECT receipt FROM sro_ingestions WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown ontology ingestion")
        receipt = json.loads(row[0])
        if "vocabulary_report_sha256" in receipt:
            report = connection.execute("SELECT data FROM sro_ingestion_files WHERE run_id=? AND path='vocabulary.json' "
                "AND length(data) <= ?", (run_id, 2 * MAX_RESPONSE_BYTES)).fetchone()
            if report is None or sha256(report[0]) != receipt["vocabulary_report_sha256"]:
                raise ValueError("Vocabulary report differs from its receipt")
            receipt["vocabulary_details"] = json.loads(report[0])
        receipt["stored_files"] = [{"path": path, "bytes": size} for path, size in connection.execute(
            "SELECT path, length(data) FROM sro_ingestion_files WHERE run_id=? ORDER BY path", (run_id,))]
    return receipt


def _source_dataset(data, source_name, root, *, visual_response=None, model=None, csv_encoding=None, csv_columns=None,
                    xml_selectors=None, _legacy_xlsx=False):
    """Source text parsing is local; no invented preliminary relation assertions."""
    if visual_response is None:
        vocabulary = NarrativeOntology.model_validate({"namespace": "urn:sr:source-reader:", "classes": {"Source": "Source"},
            "predicates": [{"id": "mentions", "label": "mentions", "subject_type": "Source", "object_type": "Source",
                            "description": "Unused vocabulary: this stage only reads source units."}]})
        empty = {"status": "completed", "model": "local-source-reader", "output": [{"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": '{"assertions":[]}'}]}]}
        manifest, files = render_narrative(data=data, source_name=source_name, ontology=vocabulary,
            model="local-source-reader", response=empty, csv_encoding=csv_encoding, csv_columns=csv_columns,
            xml_selectors=xml_selectors, _legacy_xlsx=_legacy_xlsx)
        save_narrative(root / "source", manifest, files)
        profile = "narrative"
    else:
        config = {"version": INVENTORY_VERSION, "source_name": source_name, "page_label": "image", "model": model, "strategy": "inventory"}
        files = {"config.json": canonical_json(config), "source.bin": data,
            "inventory-request.json": canonical_json(visual_request(data, source_name, model, "inventory", version=INVENTORY_VERSION)),
            "inventory-response.json": canonical_json(visual_response)}
        projected = project_visual(files)
        _save_snapshot(root / "source", files, {"version": INVENTORY_VERSION, "status": "complete",
            "package_id": projected["package_id"], "files": _hashes(files)})
        profile = "visual"
    export_relation_dataset([root / "source"], root / "dataset", profile=profile)
    return _load_dataset(root / "dataset", allow_view=False)


def _source_bundle(data, source_name, root, **options):
    return _source_dataset(data, source_name, root, **options)[1]


def _request_key(source_name, source_hash, provider, model, first_request, plan, *, proposal_version=None,
                 csv_encoding=None, csv_columns=None, xml_selectors=None):
    # Input identity remains independent of local vocabulary compilation. Every
    # previously accepted strict proposal already satisfied registry uniqueness.
    # Omitting the version retains the historical v3 native/v4 OCR identity.
    version = (OCR_VERSION if plan is not None else STRUCTURAL_VERSION) if proposal_version is None else proposal_version
    if type(version) is not int or version not in RAW_PROPOSAL_VERSIONS:
        raise ValueError("Raw ingestion requires proposal version 3 through 15")
    if plan is not None and version < OCR_VERSION:
        raise ValueError("OCR ingestion requires proposal version 4 through 15")
    if plan is None:
        fields = {"version": 1, "source_name": source_name, "source_sha256": source_hash,
            "provider": provider, "request": first_request, "proposal_instructions": INSTRUCTIONS_V2,
            "proposal_schema": proposal_schema(version=STRUCTURAL_VERSION)}
        if csv_encoding == "cp932":
            fields["csv_encoding"] = csv_encoding
        if csv_columns is not None:
            fields["csv_columns"] = list(csv_columns)
        if xml_selectors is not None:
            fields["xml_selectors"] = sorted(xml_selectors)
        if version != STRUCTURAL_VERSION:
            fields.update(proposal_version=version, proposal_instructions=proposal_instructions(version),
                          proposal_schema=proposal_schema(version=version))
    else:
        config = ProposalConfig(version=version, model=model, max_output_tokens=24000)
        fields = {"version": 2, "plan": plan, "provider": provider, "proposal_config": config.model_dump(),
            "proposal_instructions": proposal_instructions(version), "proposal_schema": proposal_schema(version=version)}
    return sha256(canonical_json(fields))


def _reserve_ingestion(connection, receipt, fingerprint, expected_snapshot, source_bytes=None):
    collection, name = receipt["collection"], receipt["name"]
    parent = receipt.get("recovered_from_run_id")
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        _schema(connection, create=True)
        _runs(connection, create=True)
        current = connection.execute("SELECT active_snapshot_id FROM sro_entries WHERE collection=? AND name=?", (collection, name)).fetchone()
        active = current[0] if current else None
        if active is not None:
            for saved, in connection.execute("SELECT receipt FROM sro_ingestions WHERE request_key=? AND collection=? AND name=?",
                                             (fingerprint, collection, name)):
                previous = json.loads(saved)
                if previous.get("vocabulary_policy", STRICT) not in (STRICT, REGISTRY):
                    continue
                if parent is not None and previous.get("recovered_from_run_id") != parent:
                    continue
                if previous["status"] == "complete" and previous.get("snapshot_id") == active:
                    from .local_ontology import _read_semantics
                    compiled, _ = _read_semantics(connection, active)
                    if "graph_snapshot_id" in previous:
                        from .ontology_graphs import _load_graphs
                        if _load_graphs(connection, compiled)[0] != previous["graph_snapshot_id"]:
                            raise ValueError("Diagram projection differs from its ingestion receipt")
                    reused = {**previous, "outcome": "already_active", "submitted_requests_this_call": 0}
                    if receipt["source_reading"] == "local_ocr":
                        reused.update(ocr_pages_this_call=0, rendered_pages_this_call=0)
                    return reused
        if active != expected_snapshot:
            raise ValueError("Entry changed; supply its expected active snapshot before generating a replacement")
        connection.execute("INSERT INTO sro_ingestions VALUES (?, ?, ?, ?, ?)",
            (receipt["run_id"], fingerprint, collection, name, canonical_json(receipt).decode()))
        if source_bytes is not None:
            connection.execute("INSERT INTO sro_ingestion_files VALUES (?, ?, ?)", (receipt["run_id"], "source.bin", source_bytes))
    return None


def _save_vocabulary(ledger, receipt, report):
    raw = canonical_json(report)
    if len(raw) > 2 * MAX_RESPONSE_BYTES:
        raise ValueError("Vocabulary report exceeds its review budget")
    receipt["vocabulary_report_sha256"] = sha256(raw)
    ledger.save(receipt, [("vocabulary.json", raw)])


def _finish_proposal(database, ledger, root, receipt, inputs, response, version, expected_snapshot, *, _legacy_rule_passages=False):
    try:
        manifest, files = render_semantic_proposal(inputs, model=receipt["model"], response=response,
                                                   version=version, vocabulary_policy=REGISTRY,
                                                   _legacy_rule_passages=_legacy_rule_passages)
    except VocabularyConflict as error:
        receipt.update(status="failed", failure_reason="vocabulary_conflict", error_type=type(error).__name__)
        _save_vocabulary(ledger, receipt, error.diagnostic)
        return receipt
    _save_snapshot(root / "proposal", files, manifest)
    for field in ("axiom_count", "path_count", "withheld_rule_count"):
        if field in manifest:
            receipt[field] = manifest[field]
    registry = json.loads(files["review.json"])["vocabulary_resolution"]
    receipt["vocabulary"] = {key: value for key, value in registry.items() if key != "repetitions"}
    if registry["repetitions"]:
        _save_vocabulary(ledger, receipt, registry)
    if manifest["proposal_status"] == "abstained":
        receipt.update(status="abstained", stage="complete", claim_count=0)
        ledger.save(receipt, [("review.json", files["review.json"])])
        return receipt
    receipt.update(stage="activating", proposed_snapshot_id=manifest["semantic_snapshot_id"])
    ledger.save(receipt)
    completed = {}

    def commit_receipt(connection, imported):
        completed.update(receipt, status="complete", stage="complete", snapshot_id=imported["snapshot_id"],
            claim_count=manifest["claim_count"], archive_id=imported["archive_id"], outcome=imported["outcome"],
            readback_verified=True, review_status="unreviewed")
        if "graph_snapshot_id" in imported:
            completed.update(graph_snapshot_id=imported["graph_snapshot_id"], graphs=imported["graphs"])
        updated = connection.execute("UPDATE sro_ingestions SET receipt=? WHERE run_id=?",
            (canonical_json(completed).decode(), receipt["run_id"]))
        if updated.rowcount != 1:
            raise ValueError("Ontology ingestion receipt disappeared")

    import_ontology(root / "proposal", database, collection=receipt["collection"], name=receipt["name"],
                    expected_snapshot=expected_snapshot, _on_commit=commit_receipt)
    return completed


def ingest_ontology_source(source, database, *, model="gpt-6-luna", collection="default", name=None,
                           expected_snapshot=None, execute=False, api_key=None, complete=None,
                           adapter_id=None, transport=None, ocr=None, ocr_engine="auto",
                           ocr_languages=None, ocr_dpi=144, pages=None, ocr_reader=None,
                           proposal_version=UNIVERSAL_VERSION, csv_encoding=None, csv_columns=None, xml_selectors=None):
    """Parse, propose and import from a raw file; ``complete`` can wrap a local model.

    The injected callable receives one Responses-shaped request and returns one
    complete normalized response. Host code owns that adapter and its credentials.
    Default transport uses OpenAI; retrieval tools never invoke this function.
    All formats default to protocol v5. Select v6 to propose membership declarations
    and binary xor/iff expressions, v7 for ordered paths, v8 for source-bound step
    qualifiers, v9 for locally quoted rules, v10 for explicit PDF enumerations,
    v11 for nested list scopes, v12 for Boolean conditions, or v13 for conditions
    with explicit grouping and negation. V14 adds explicit exclusive choice and
    records the source of withheld conditions. V15 proposes source-local approval
    action types. OCR supports v4 and later.
    """
    source = Path(source)
    if type(proposal_version) is not int or proposal_version not in RAW_PROPOSAL_VERSIONS:
        raise ValueError("Raw ingestion requires proposal version 3 through 15")
    if ocr is not None and proposal_version < OCR_VERSION:
        raise ValueError("OCR ingestion requires proposal version 4 through 15")
    if complete is not None and (not callable(complete) or not isinstance(adapter_id, str) or not adapter_id.strip()):
        raise ValueError("A host model callable requires a stable adapter_id for replay and reuse")
    if complete is None and adapter_id is not None:
        raise ValueError("adapter_id belongs to an injected host model callable")
    provider = adapter_id if complete is not None else "openai-responses"
    if len(provider) > 256:
        raise ValueError("adapter_id must contain at most 256 characters")
    _collection(collection)
    name = source.name if name is None else name
    _name(name)
    if expected_snapshot is not None:
        _snapshot(expected_snapshot)
    with source.open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    if ocr is None and (ocr_engine != "auto" or ocr_languages is not None or ocr_dpi != 144 or pages is not None or ocr_reader is not None):
        raise ValueError("OCR options require ocr='auto' or 'always'")
    if ocr_reader is not None and (not callable(ocr_reader) or ocr_engine != "auto" or ocr_languages is not None):
        raise ValueError("A host OCR reader owns its engine and language settings")
    if ocr is not None and csv_encoding is not None:
        raise ValueError("csv_encoding cannot be used with OCR")
    if ocr is not None and csv_columns is not None:
        raise ValueError("csv_columns cannot be used with OCR")
    if xml_selectors is not None and (source.suffix.lower() != ".xml" or ocr is not None):
        raise ValueError("xml_selectors require an XML file without OCR")
    plan = None
    if ocr is not None:
        from .ocr_readers import local_reader
        from .ocr_sources import plan_ocr
        ocr_reader = local_reader(ocr_engine, ocr_languages) if ocr_reader is None else ocr_reader
        plan = plan_ocr(data, source.name, mode=ocr, dpi=ocr_dpi, pages=pages,
                        reader_signature=getattr(ocr_reader, "signature", None))
    template = None if plan is not None else csv_template(data, source.name, csv_encoding=csv_encoding, csv_columns=csv_columns)
    text_options = dict(csv_encoding=csv_encoding, csv_columns=csv_columns, xml_selectors=xml_selectors)
    reading = (read_source(data, source.name, **text_options)
               if plan is None and template is None else None)
    visual = reading is not None and reading["needs_transcription"]
    with TemporaryDirectory(prefix="sr-ontology-") as scratch, closing(_IngestionLedger(database)) as ledger:
        root = Path(scratch)
        inputs = request = None
        if reading is not None:
            inputs = None if visual else _source_bundle(data, source.name, root, **text_options)
            request = (visual_request(data, source.name, model, "inventory", version=INVENTORY_VERSION) if visual
                       else proposal_request(inputs, model=model, version=proposal_version))
        key_input = request
        if template is not None:
            config = ProposalConfig(version=proposal_version, model=model, max_output_tokens=24000)
            key_input = {"csv_template": 1, "config": config.model_dump()}
        fingerprint = _request_key(source.name, sha256(data), provider, model, key_input, plan,
                                   proposal_version=proposal_version, **text_options)
        receipt = {"version": 1, "run_id": uuid4().hex, "status": "prepared", "stage": "prepared",
            "collection": collection, "name": name, "source_name": source.name, "source_sha256": sha256(data),
            "model": model, "provider": "host_callable" if complete is not None else "openai",
            "adapter_id": provider, "vocabulary_policy": REGISTRY, "proposal_version": proposal_version,
            **({"csv_encoding": csv_encoding} if csv_encoding == "cp932" else {}),
            "planned_model_requests": 2 if visual else 1, "submitted_requests": 0,
            "automatic_retries": 0, "source_reading": "local_ocr" if plan is not None else "visual_model" if visual else "local_embedded_text",
            "semantic_validation": "not_performed", "warnings": (
                ["Image readings and regions are unverified model candidates."] if visual
                else (template or reading or {}).get("warnings", [])), "stages": []}
        if xml_selectors is not None:
            receipt["xml_selectors"] = reading["xml_selectors"]
        if csv_columns is not None:
            scope = template if template is not None else reading
            receipt.update(csv_columns=scope["csv_columns"], source_column_count=scope["source_column_count"])
        if template is not None:
            receipt.update(status="source_only", stage="complete", source_reading="csv_template",
                           planned_model_requests=0, claim_count=0,
                           csv_template={k: v for k, v in template.items() if k != "warnings"})
        if plan is not None:
            receipt.update(ocr_plan=plan, ocr_pages_read=0, rendered_pages=0)
        reused = ledger.reserve(receipt, fingerprint, expected_snapshot, data)
        if reused is not None:
            return reused
        if template is not None:
            return receipt
        first_stage = "visual" if visual else "semantics"
        if request is not None:
            ledger.save(receipt, [(first_stage + "-request.json", canonical_json(request))])

        def submit(stage, wire, *, saved=False):
            if not saved:
                ledger.save(receipt, [(stage + "-request.json", canonical_json(wire))])
            receipt.update(status="running", stage=stage + "_submitting")
            receipt["submitted_requests"] += 1
            record = {"stage": stage, "request_sha256": sha256(canonical_json(wire)), "status": "submitted"}
            receipt["stages"].append(record)
            ledger.save(receipt)
            # A host can replace the database with a saved copy during its call.
            # Reopen its current path at the next checkpoint (also on failure).
            ledger.close()
            if complete is not None:
                result = complete(wire)
                body = canonical_json(result)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise ValueError("Host response exceeds the bounded protocol")
            else:
                with httpx.Client(timeout=300, follow_redirects=False, transport=transport) as client:
                    with client.stream("POST", "https://api.openai.com/v1/responses", content=canonical_json(wire),
                        headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"}) as reply:
                        buffer = bytearray()
                        for chunk in reply.iter_bytes(chunk_size=65536):
                            if len(buffer) + len(chunk) > MAX_RESPONSE_BYTES:
                                ledger.save(receipt, [(stage + "-response.partial", bytes(buffer))])
                                ledger.close()
                                raise ValueError("Model response exceeds 8 MiB")
                            buffer.extend(chunk)
                        body = bytes(buffer)
                        record["http_status"] = reply.status_code
                        ledger.save(receipt, [(stage + "-response.json", body)])
                        ledger.close()
                        reply.raise_for_status()
                        if reply.status_code != 200:
                            raise ValueError("Unexpected model acknowledgement")
                record.update(status="received", response_sha256=sha256(body))
                receipt["stage"] = stage + "_validating"
                ledger.save(receipt)
                result = json.loads(body)
            if complete is not None:
                ledger.save(receipt, [(stage + "-response.json", body)])
            record.update(status="received", response_sha256=sha256(body))
            receipt["stage"] = stage + "_validating"
            ledger.save(receipt)
            return result

        try:
            if plan is not None:
                from .ocr_sources import render_ocr
                receipt.update(stage="ocr_reading")
                recorded = set()
                def record(path, raw):
                    recorded.add(path)
                    if path.startswith("frame-"):
                        receipt["rendered_pages"] += 1
                    if path.startswith("page-") and json.loads(raw)["method"] == "ocr":
                        receipt["ocr_pages_read"] += 1
                    ledger.save(receipt, [("ocr/" + path, raw)])
                record("ocr-config.json", canonical_json(plan))
                def read_frame(frame):
                    ledger.close()
                    return ocr_reader(frame)
                manifest, files = render_ocr(data, plan, read_frame, record=record)
                receipt["warnings"] = manifest["warnings"]
                ledger.save(receipt, [("ocr/" + path, raw) for path, raw in files.items()
                    if path not in recorded and path != "source.bin"] + [("ocr/manifest.json", canonical_json(manifest))])
                _save_snapshot(root / "source", files, manifest)
                export_relation_dataset([root / "source"], root / "dataset", profile="narrative")
                inputs = _load_dataset(root / "dataset", allow_view=False)[1]
                request = proposal_request(inputs, model=model, version=proposal_version)
                receipt.update(stage="prepared")
                ledger.save(receipt, [("semantics-request.json", canonical_json(request))])
            if not execute:
                return receipt
            secret = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
            if complete is None and (not isinstance(secret, str) or not secret.strip()):
                raise ValueError("Credential unavailable")
            if visual:
                result = submit("visual", request, saved=True)
                inputs = _source_bundle(data, source.name, root, visual_response=result, model=model)
                request = proposal_request(inputs, model=model, version=proposal_version)
            response = submit("semantics", request, saved=not visual)
            return _finish_proposal(database, ledger, root, receipt, inputs, response, proposal_version, expected_snapshot)
        except httpx.HTTPStatusError as error:
            receipt.update(status="failed" if error.response.status_code < 500 else "unknown",
                failure_reason="model_request_failed", error_type=type(error).__name__)
        except (httpx.TransportError, OSError) as error:
            receipt.update(status="failed" if receipt["stage"] == "ocr_reading" else "unknown",
                failure_reason="execution_outcome_unknown", error_type=type(error).__name__)
        except Exception as error:
            receipt.update(status="unknown" if receipt["stage"].endswith("_submitting") else "failed",
                failure_reason="ingestion_not_completed", error_type=type(error).__name__)
        ledger.save(receipt)
        return receipt
