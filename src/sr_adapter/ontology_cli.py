"""Local ontology CLI; provider calls require an explicit --execute."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import uuid


_GRAPH_COMMANDS = {
    "graphs": "List the diagrams in one document version",
    "inspect-graph": "Read the authored nodes, arrows and evidence of one diagram",
    "neighbors": "Read incoming or outgoing arrows for one local node ID",
    "route": "Find one shortest directed route in one diagram",
    "bind-graph": "Bind a diagram's arrows to a local route policy",
    "inspect-policy": "Read a saved route policy and its pinned bindings",
    "inspect-history": "Find simulated approvals by holder, application, operation, signer or grant",
    "record-history": "Save an ordered simulated approval history for a timed policy",
    "guarded-route": "Evaluate a route with a saved policy and supplied facts",
}


def _graph_options(command):
    command.add_argument("--graphs", action="store_true", help="Enable diagram navigation tools")
    command.add_argument("--scenarios", type=Path,
                         help="JSON object of named route scenarios, up to 64 KiB (requires --graphs, use - for stdin)")


def add_parser(commands):
    from .local_ontology import DEFAULT_LIST_LIMIT, MAX_BATCH_INSPECTIONS, SEARCH_VERIFICATION_MODES
    from .semantic_proposals import RAW_PROPOSAL_VERSIONS, UNIVERSAL_VERSION

    parser = commands.add_parser("ontology", help="Ingest raw sources into one reusable local SQLite ontology")
    sub = parser.add_subparsers(dest="ontology_command", required=True)
    scheduler = sub.add_parser("schedule-recovery", help="Compare feasible timings of reviewed actions locally")
    scheduler.add_argument("request", type=Path, help="Scheduling JSON with explicit eligibility, offices and needs")
    scheduler.add_argument("--database", type=Path, help="Write a new verified SQLite schedule archive")
    saved = sub.add_parser("inspect-schedule", help="Recompute and read one recorded recovery schedule")
    saved.add_argument("--schedule", default="recovery")
    trace = sub.add_parser("trace-recovery", help="Trace a reviewed recovery schedule back to its evidence")
    trace.add_argument("--schedule", required=True)
    trace.add_argument("--plan-no", type=int)
    review = sub.add_parser("review-requirements", help="Score claims against a separate reference")
    review.add_argument("rubric", type=Path, help="Reference array for this run only")
    review.add_argument("--run-id", default="extraction")
    review.add_argument("--offset", type=int, default=0)
    review.add_argument("--limit", type=int, default=20)
    lookup = sub.add_parser("lookup-role", help="Disambiguate a value by a second directed relationship")
    lookup.add_argument("--run-id", default="extraction")
    for field in ("document", "subject", "predicate", "via-document", "via-predicate"):
        lookup.add_argument("--" + field, required=True)
    lookup.add_argument("--role", choices=("subject", "object"), required=True)
    audit = sub.add_parser("audit-work", help="Find disconnected requirements, alternatives and impacts")
    audit.add_argument("--run-id", default="extraction")
    audit.add_argument("--document", help="Required when the run contains several work documents")
    for command in (saved, trace, review, lookup, audit):
        command.add_argument("--database", required=True, type=Path)
        command.add_argument("--archive-id", required=True)
    extraction = sub.add_parser("requirements", help="Prepare a scoped recovery extraction or archive an answer")
    extraction.add_argument("spec", type=Path, help="Selected passages, terms and relations as JSON")
    extraction.add_argument("--out", required=True, type=Path, help="New local directory")
    source = extraction.add_mutually_exclusive_group()
    source.add_argument("--execute", action="store_true", help="Submit one explicit gpt-6-luna request")
    source.add_argument("--answer", type=Path, help="Offline candidate JSON (requires --request-id)")
    extraction.add_argument("--request-id", help="Pinned request identity for offline import")
    inspect = sub.add_parser("inspect-requirements", help="Read directed claims and their selected source passages")
    inspect.add_argument("--database", required=True, type=Path)
    inspect.add_argument("--archive-id", required=True)
    inspect.add_argument("--run-id", default="extraction")
    inspect.add_argument("--term")
    inspect.add_argument("--predicate")
    inspect.add_argument("--claim-no", type=int)
    inspect.add_argument("--offset", type=int, default=0)
    inspect.add_argument("--limit", type=int, default=20)
    compare = sub.add_parser("compare-requirements", help="Compare claims and quotes from two identical requests")
    for field in ("left", "right"):
        compare.add_argument(field, type=Path)
        compare.add_argument(f"--{field}-id", required=True)
    compare.add_argument("--run-id", default="extraction")
    compare.add_argument("--right-run-id")
    for action, help_text in _GRAPH_COMMANDS.items():
        command = sub.add_parser(action, help=help_text)
        command.add_argument("--database", required=True, type=Path)
        command.add_argument("--collection", default="default")
        if action in {"inspect-policy", "guarded-route", "record-history", "inspect-history"}:
            command.add_argument("--policy-id", required=True)
        else:
            command.add_argument("--name", required=True)
            command.add_argument("--snapshot-id", required=action != "graphs")
            if action != "graphs":
                command.add_argument("--graph-id", required=True)
        if action == "bind-graph":
            command.add_argument("--authority", type=Path, help="Optional pinned authority graph and dependency JSON")
            command.add_argument("--bindings", type=Path, required=True,
                                 help="JSON array of edge bindings, up to 1 MiB (use - for stdin)")
        if action == "record-history":
            command.add_argument("--events", type=Path, required=True,
                                 help="JSON array of approval events, up to 1 MiB (use - for stdin)")
        if action in {"guarded-route", "inspect-history"}:
            required = action == "inspect-history"
            command.add_argument("--history-id", required=required, help="Saved simulation for a timed policy")
            command.add_argument("--as-of", required=required, help="Time with seconds and UTC offset for a timed policy")
            command.add_argument("--principal-id", help="Principal whose approval is required")
            command.add_argument("--object-id", help="Exact object or application ID")
            command.add_argument("--operation-id", help="Exact business operation")
            command.add_argument("--actor-id", help="Actual signer" if required else "Simulate actions with --grant-id")
            command.add_argument("--grant-id", help="Any grant in the chain" if required else "Exact grant for --actor-id")
            if required:
                command.add_argument("--depends-on-grant-id",
                                     help="Follow a grant through delegation and grant approvals, including survivors")
                command.add_argument("--compare-revocation", action="store_true",
                                     help="Compare without the approval cancellation at --as-of for --depends-on-grant-id")
        if action == "guarded-route":
            command.add_argument("--proof", action="store_true", help="Assemble a scoped approval proof in SQLite")
            mode = command.add_mutually_exclusive_group()
            mode.add_argument("--compare-revocation-of", metavar="GRANT_ID",
                              help="Include the same route without one approval cancellation at --as-of (implies --proof)")
            mode.add_argument("--restoration", metavar="OPTIONS", nargs="?", type=Path, const=True,
                              help="Find minimum changes or compare plans (implies --proof). Optional JSON with max_checks or forward.planning")
            command.add_argument("--facts", type=Path, required=True,
                                 help="JSON map of policy fact names to true, false or null, up to 64 KiB (use - for stdin)")
        if action == "neighbors":
            command.add_argument("--node-id", required=True)
            command.add_argument("--direction", choices=("outgoing", "incoming", "both"), default="outgoing")
        if action in {"route", "guarded-route"}:
            command.add_argument("--source-id", required=True)
            command.add_argument("--target-id", required=True)
            command.add_argument("--max-hops", type=int, default=8, help="1..32 directed arrows (default 8)")
    for name in ("ingest", "import", "ingest-graphs", "recover", "list", "search", "inspect", "inspect-path", "evaluate", "status", "tools", "call"):
        if name == "ingest-graphs":
            command = sub.add_parser(name, help="Store Markdown Mermaid diagrams locally without a model")
        else:
            command = sub.add_parser(name)
        command.add_argument("--database", required=True, type=Path)
        if name in {"ingest", "import", "ingest-graphs"}:
            command.add_argument("source", type=Path)
            command.add_argument("--name", help="Document entry name; defaults to its source filename")
        if name in {"ingest", "import", "ingest-graphs", "recover"}:
            command.add_argument("--expected-snapshot", help="Current version required to replace a document")
        if name not in {"status", "recover", "tools", "call"}:
            command.add_argument("--collection", default="default")
        if name == "ingest":
            command.add_argument("--model", default="gpt-6-luna")
            command.add_argument("--xml-select", dest="xml_selectors", action="append", metavar="ID",
                                 help="Repeat an exact indexed XML path or e-Gov / UK legislative locator")
            command.add_argument("--csv-encoding", choices=("utf-8", "cp932"),
                                 help="Character encoding of a CSV or TSV source (default utf-8)")
            command.add_argument("--csv-columns", type=int, nargs="+", metavar="COLUMN",
                                 help="Select strictly increasing original one-based CSV or TSV column numbers")
            command.add_argument("--proposal-version", type=int, choices=RAW_PROPOSAL_VERSIONS, default=UNIVERSAL_VERSION,
                                 help="Generation protocol (default v5, OCR requires v4+). "
                                      "V6 adds cited instance_of and binary xor/iff. V7 adds ordered evidence paths. "
                                      "V8 binds qualifications to path steps. V9 quotes rule targets and qualifications within a provision or row. "
                                      "V10 binds explicit PDF list items to their lead. V11 preserves scopes through nested lists. "
                                      "V12 adds quoted Boolean conditions. V13 verifies grouping and negation against the source. "
                                      "V14 adds explicit exclusive choice and source-scoped review findings. "
                                      "V15 proposes source-local approval action types.")
            command.add_argument("--ocr", choices=("auto", "always"), help="Read PDF/image pages locally, retaining pixels for the model")
            command.add_argument("--ocr-engine", choices=("auto", "vision", "tesseract"), default="auto")
            command.add_argument("--ocr-languages", nargs="+", help="Engine-specific language identifiers")
            command.add_argument("--ocr-dpi", type=int, default=144)
            command.add_argument("--pages", nargs="+", type=int, help="Increasing 1-based physical PDF pages (at most 12)")
            command.add_argument("--execute", action="store_true", help="Send source content to the selected OpenAI model")
        if name == "search":
            command.add_argument("query", nargs="?", default="")
            command.add_argument("--name")
            command.add_argument("--snapshot-id")
            command.add_argument("--kind", choices=("all", "claim", "term"), default="all")
            command.add_argument("--status")
            command.add_argument("--modality")
            command.add_argument("--limit", type=int, default=20)
            command.add_argument("--offset", type=int, default=0)
            command.add_argument("--verification", choices=SEARCH_VERIFICATION_MODES, default="auto",
                                 help="Use canonical to verify each selected ontology for this search")
        if name == "list":
            command.add_argument("--limit", type=int, default=DEFAULT_LIST_LIMIT)
            command.add_argument("--offset", type=int, default=0)
        if name in {"inspect", "inspect-path", "evaluate"}:
            command.add_argument("--name", required=True)
            command.add_argument("--snapshot-id", required=True)
        if name == "inspect-path":
            command.add_argument("--path-id", required=True)
        if name == "inspect":
            command.add_argument("--vocabulary-offset", type=int, default=0, help="Offset from vocabulary_review.next_inspect")
            command.add_argument("--kind", required=True, choices=("claim", "term"))
            command.add_argument("--id", required=True)
        if name == "evaluate":
            command.add_argument("--id", required=True)
            command.add_argument("--facts", type=Path, required=True, help="JSON map from fact ID to true, false or null (use - for stdin)")
        if name in {"status", "recover"}:
            command.add_argument("run_id")
        if name in {"tools", "call"}:
            command.add_argument("--collections", nargs="+", required=True)
            _graph_options(command)
        if name == "call":
            command.add_argument("tool")
            command.add_argument("--arguments", type=Path, required=True, help="JSON object of tool arguments")
    batch = sub.add_parser("inspect-batch", help="Read an ordered list of exact search references together")
    batch.add_argument("--database", required=True, type=Path)
    batch.add_argument("--references", required=True, type=Path,
                       help=f"JSON array of 1..{MAX_BATCH_INSPECTIONS} search references (128 KiB maximum); use - for stdin")
    batch.add_argument("--packed", action="store_true", help="Return losslessly packed evidence for a model")
    index = sub.add_parser("index", help="Build or refresh the local search index")
    index.add_argument("--database", required=True, type=Path)
    ask = sub.add_parser("ask", help="Ask Luna about named documents and save the answer")
    ask.add_argument("question")
    ask.add_argument("--database", type=Path, required=True)
    ask.add_argument("--collection", default="default")
    ask.add_argument("--target", action="append", required=True, help="Exact document name; repeat for more targets")
    ask.add_argument("--out", type=Path, help="New answer directory (default: ontology-answers/<id>)")
    ask.add_argument("--max-rounds", type=int, default=6)
    ask.add_argument("--max-inspections", type=int, default=12,
                     help="Distinct evidence pages (1..24, default 12) within the shared 24 tool calls")
    ask.add_argument("--snapshot-mode", choices=("copy", "wal"), default="copy",
                     help="Pin a private database copy (default) or a read transaction on a local WAL database")
    _graph_options(ask)
    ask.add_argument("--execute", action="store_true", help="Send the question and retrieved evidence to OpenAI")
    ask.add_argument("--json", action="store_true", help="Emit the answer and citations as JSON")
    show = sub.add_parser("show-answer", help="Read an answer and its saved citations offline")
    show.add_argument("run", type=Path, help="Answer directory created by ask")
    show.add_argument("--citation", type=int, help="Show the full passage for this citation number")
    show.add_argument("--database", type=Path, help="Original ontology database when exporting a source")
    show.add_argument("--source-out", type=Path, help="Export the selected citation's archived source to a new file")
    show.add_argument("--json", action="store_true", help="Emit the answer and citations as JSON")
    for name in ("list", "search", "inspect", "inspect-path", "evaluate", "inspect-batch", "graphs",
                 "inspect-graph", "neighbors", "route", "inspect-policy", "inspect-history", "guarded-route",
                 "ask", "show-answer", "tools", "call", "status", "inspect-requirements",
                 "inspect-schedule", "trace-recovery", "review-requirements", "lookup-role", "audit-work"):
        sub.choices[name].add_argument("--replica-id", help="Read --database as a pinned Parquet/Delta folder or DuckDB replica")


def _read_json(path, expected, *, limit=64 * 1024):
    """Bound host inputs and reject ambiguous keys at every object depth."""

    from .ontology_json import loads

    source = nullcontext(sys.stdin.buffer) if path == Path("-") else path.open("rb")
    with source as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON input exceeds the byte limit")
    value = loads(raw)
    if not isinstance(value, expected):
        raise ValueError("Unexpected JSON input type")
    return value


def _graph_kwargs(args):
    options = {"include_graphs": args.graphs}
    if args.scenarios is not None:
        if not args.graphs:
            raise ValueError("--scenarios requires --graphs")
        options["route_scenarios"] = _read_json(args.scenarios, dict)
    return options


def handle(args):
    if getattr(args, "replica_id", None) is not None:
        from copy import copy
        from .portable_database import open_replica

        if not args.database or getattr(args, "snapshot_mode", None) == "wal":
            raise ValueError("Use a replica path and copy mode for local readback")
        with open_replica(args.database, expected_id=args.replica_id) as db:
            local = copy(args)
            local.database, local.replica_id = db, None
            return handle(local)
    from .local_ontology import (
        build_ontology_search_index,
        import_ontology,
        inspect_ontology,
        list_ontologies,
        search_ontology,
    )
    from .ontology_tools import OntologyTools
    command = args.ontology_command
    if command == "audit-work":
        from .requirement_binding import audit_requirement_work

        return audit_requirement_work(args.database, expected_id=args.archive_id, run_id=args.run_id,
                                      document=args.document)
    if command == "lookup-role":
        from .requirement_roles import lookup_requirement_role

        return lookup_requirement_role(args.database, expected_id=args.archive_id, run_id=args.run_id,
                                       document=args.document, subject=args.subject, predicate=args.predicate,
                                       via_document=args.via_document, via_predicate=args.via_predicate, role=args.role)
    if command == "trace-recovery":
        from .recovery_study import trace_recovery

        return trace_recovery(args.database, expected_id=args.archive_id, schedule=args.schedule, plan_no=args.plan_no)
    if command == "inspect-schedule":
        from .schedule_archive import read_schedule_archive

        data = read_schedule_archive(args.database, expected_id=args.archive_id)
        if args.schedule not in data["schedules"]:
            raise ValueError("Unknown schedule")
        return {"archive_id": data["archive_id"], "simulation": data["schedules"][args.schedule]}
    if command == "review-requirements":
        from .requirement_review import review_requirement_run

        return review_requirement_run(args.database, expected_id=args.archive_id, run_id=args.run_id,
                                      offset=args.offset, limit=args.limit,
                                      rubric=_read_json(args.rubric, list, limit=2 * 1024 * 1024))
    if command == "compare-requirements":
        from .requirement_archive import compare_requirement_runs

        return compare_requirement_runs(args.left, args.right, left_id=args.left_id, right_id=args.right_id,
                                        run_id=args.run_id, right_run_id=args.right_run_id)
    if command == "schedule-recovery":
        from .recovery_schedule import schedule_recovery
        from .schedule_archive import write_schedule_archive

        try:
            simulation = schedule_recovery(**_read_json(args.request, dict, limit=2 * 1024 * 1024))
        except TypeError as exc:
            raise ValueError("Invalid schedule request fields") from exc
        result = {"simulation": simulation}
        if args.database:
            result["archive_id"] = write_schedule_archive(args.database, {"recovery": simulation})
        return result
    if command == "inspect-requirements":
        from .requirement_archive import inspect_requirement_archive

        return inspect_requirement_archive(args.database, expected_id=args.archive_id, run_id=args.run_id,
                                           term=args.term, predicate=args.predicate, claim_no=args.claim_no,
                                           offset=args.offset, limit=args.limit)
    if command == "requirements":
        from .requirement_runtime import propose_requirements

        return propose_requirements(
            _read_json(args.spec, dict, limit=512 * 1024), args.out, execute=args.execute,
            answer=_read_json(args.answer, dict, limit=2 * 1024 * 1024) if args.answer else None,
            request_id=args.request_id,
        )
    if command == "ingest-graphs":
        from .ontology_graphs import DiagramInputError, ingest_ontology_graphs
        try:
            return ingest_ontology_graphs(args.source, args.database, collection=args.collection,
                                          name=args.name, expected_snapshot=args.expected_snapshot)
        except DiagramInputError as error:
            return {"status": "failed", "error_type": "DiagramInputError", "message": str(error)}
    if command == "inspect-policy":
        from .ontology_routes import inspect_ontology_policy
        return inspect_ontology_policy(args.database, collection=args.collection, policy_id=args.policy_id)
    if command == "inspect-history":
        from .ontology_routes import inspect_ontology_history
        return inspect_ontology_history(args.database, collection=args.collection, policy_id=args.policy_id,
                                        history_id=args.history_id, as_of=args.as_of, principal_id=args.principal_id,
                                        object_id=args.object_id, operation_id=args.operation_id,
                                        actor_id=args.actor_id, grant_id=args.grant_id,
                                        depends_on_grant_id=args.depends_on_grant_id,
                                        compare_revocation=args.compare_revocation)
    if command == "record-history":
        from .ontology_routes import record_ontology_history
        return record_ontology_history(args.database, collection=args.collection, policy_id=args.policy_id,
                                       events=_read_json(args.events, list, limit=1024 * 1024))
    if command == "guarded-route":
        from .ontology_routes import evaluate_ontology_route
        approval = {"principal_id": args.principal_id, "object_id": args.object_id, "operation_id": args.operation_id}
        signer = {"actor_id": args.actor_id, "grant_id": args.grant_id}
        proof = {} if args.proof else None
        if args.compare_revocation_of is not None:
            proof = {"compare_revocation_of": args.compare_revocation_of}
        if args.restoration is not None:
            proof = {"restoration": {} if args.restoration is True else _read_json(args.restoration, dict)}
        return evaluate_ontology_route(args.database, collection=args.collection, policy_id=args.policy_id,
                                       source_id=args.source_id, target_id=args.target_id, max_hops=args.max_hops,
                                       facts=_read_json(args.facts, dict), history_id=args.history_id,
                                       as_of=args.as_of, proof=proof,
                                       approval_scope=approval if any(v is not None for v in approval.values()) else None,
                                       signer=signer if any(v is not None for v in signer.values()) else None)
    if command in _GRAPH_COMMANDS:
        from .ontology_graphs import (
            find_ontology_route, inspect_ontology_graph, list_ontology_graphs, ontology_graph_neighbors,
        )
        scope = {"collection": args.collection, "name": args.name, "snapshot_id": args.snapshot_id}
        if command == "graphs":
            return list_ontology_graphs(args.database, **scope)
        scope["graph_id"] = args.graph_id
        if command == "bind-graph":
            from .ontology_routes import bind_ontology_graph
            authority = _read_json(args.authority, dict) if args.authority is not None else None
            return bind_ontology_graph(args.database, **scope, authority=authority,
                                       bindings=_read_json(args.bindings, list, limit=1024 * 1024))
        if command == "inspect-graph":
            return inspect_ontology_graph(args.database, **scope)
        if command == "neighbors":
            return ontology_graph_neighbors(args.database, **scope, node_id=args.node_id, direction=args.direction)
        return find_ontology_route(args.database, **scope, source_id=args.source_id, target_id=args.target_id,
                                   max_hops=args.max_hops)
    if command == "ask":
        from .ontology_answer import read_ontology_answer
        from .ontology_ask import ask_ontology

        destination = args.out or Path("ontology-answers") / uuid.uuid4().hex
        receipt = ask_ontology(
            args.database, collection=args.collection, targets=args.target, question=args.question,
            destination=destination, execute=args.execute, max_rounds=args.max_rounds, max_inspections=args.max_inspections,
            snapshot_mode=args.snapshot_mode, **_graph_kwargs(args),
        )
        if "inspections_sha256" in receipt:
            return read_ontology_answer(destination)
        return receipt
    if command == "show-answer":
        from .ontology_answer import read_ontology_answer

        return read_ontology_answer(
            args.run, citation=args.citation, database=args.database, source_out=args.source_out,
        )
    if command == "inspect-batch":
        from .local_ontology import inspect_ontology_batch

        source = nullcontext(sys.stdin.buffer) if args.references == Path("-") else args.references.open("rb")
        with source as stream:
            raw = stream.read(128 * 1024 + 1)
        if len(raw) > 128 * 1024:
            raise ValueError("Reference list exceeds 128 KiB")
        inspections = inspect_ontology_batch(args.database, references=json.loads(raw))
        if args.packed:
            from .ontology_context import pack_ontology_context

            return {"status": "complete", "context": pack_ontology_context(inspections)}
        return {"status": "complete", "inspections": inspections}
    if command == "ingest":
        from .ontology_ingest import ingest_ontology_source
        return ingest_ontology_source(args.source, args.database, model=args.model, collection=args.collection,
            name=args.name, expected_snapshot=args.expected_snapshot, execute=args.execute,
            ocr=args.ocr, ocr_engine=args.ocr_engine, ocr_languages=args.ocr_languages, ocr_dpi=args.ocr_dpi, pages=args.pages,
            proposal_version=args.proposal_version, csv_encoding=args.csv_encoding, csv_columns=args.csv_columns,
            xml_selectors=args.xml_selectors)
    if command == "import":
        return import_ontology(args.source, args.database, collection=args.collection,
            name=args.name, expected_snapshot=args.expected_snapshot)
    if command == "list":
        return list_ontologies(args.database, collection=args.collection, limit=args.limit, offset=args.offset)
    if command == "index":
        return build_ontology_search_index(args.database)
    if command == "search":
        return search_ontology(args.database, **{key: getattr(args, key) for key in
            ("collection", "query", "name", "snapshot_id", "kind", "status", "modality", "limit", "offset",
             "verification")})
    if command == "inspect-path":
        from .local_ontology import inspect_ontology_path
        return inspect_ontology_path(args.database, collection=args.collection, name=args.name,
                                     snapshot_id=args.snapshot_id, path_id=args.path_id)
    if command == "inspect":
        return inspect_ontology(args.database, **{key: getattr(args, key) for key in
            ("collection", "name", "snapshot_id", "kind", "id", "vocabulary_offset")})
    if command == "evaluate":
        from .local_ontology import evaluate_ontology_claim

        return evaluate_ontology_claim(args.database, collection=args.collection, name=args.name, snapshot_id=args.snapshot_id,
                                       id=args.id, facts=_read_json(args.facts, dict))
    if command == "status":
        from .ontology_ingest import ontology_ingestion_status
        return ontology_ingestion_status(args.database, args.run_id)
    if command == "recover":
        from .ontology_recovery import recover_ontology_ingestion
        return recover_ontology_ingestion(args.database, args.run_id, expected_snapshot=args.expected_snapshot)
    tools = OntologyTools(args.database, tuple(args.collections), **_graph_kwargs(args))
    if command == "tools":
        return {"status": "complete", "tools": tools.definitions()}
    with args.arguments.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Tool arguments exceed 64 KiB")
    return tools.call(args.tool, json.loads(raw))
