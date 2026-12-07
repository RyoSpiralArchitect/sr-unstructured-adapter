"""Local ontology CLI; provider calls require an explicit --execute."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import uuid


def add_parser(commands):
    from .local_ontology import DEFAULT_LIST_LIMIT, MAX_BATCH_INSPECTIONS, SEARCH_VERIFICATION_MODES
    from .semantic_proposals import RAW_PROPOSAL_VERSIONS, UNIVERSAL_VERSION

    parser = commands.add_parser("ontology", help="Ingest raw sources into one reusable local SQLite ontology")
    sub = parser.add_subparsers(dest="ontology_command", required=True)
    for name in ("ingest", "import", "recover", "list", "search", "inspect", "inspect-path", "evaluate", "status", "tools", "call"):
        command = sub.add_parser(name)
        command.add_argument("--database", required=True, type=Path)
        if name in {"ingest", "import"}:
            command.add_argument("source", type=Path)
            command.add_argument("--name", help="Document entry name; defaults to its source filename")
        if name in {"ingest", "import", "recover"}:
            command.add_argument("--expected-snapshot", help="Current version required to replace a document")
        if name not in {"status", "recover", "tools", "call"}:
            command.add_argument("--collection", default="default")
        if name == "ingest":
            command.add_argument("--model", default="gpt-6-luna")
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
                                      "V14 adds explicit exclusive choice and source-scoped review findings.")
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
    ask.add_argument("--snapshot-mode", choices=("copy", "wal"), default="copy",
                     help="Pin a private database copy (default) or a read transaction on a local WAL database")
    ask.add_argument("--execute", action="store_true", help="Send the question and retrieved evidence to OpenAI")
    ask.add_argument("--json", action="store_true", help="Emit the answer and citations as JSON")
    show = sub.add_parser("show-answer", help="Read an answer and its saved citations offline")
    show.add_argument("run", type=Path, help="Answer directory created by ask")
    show.add_argument("--citation", type=int, help="Show the full passage for this citation number")
    show.add_argument("--database", type=Path, help="Original ontology database when exporting a source")
    show.add_argument("--source-out", type=Path, help="Export the selected citation's archived source to a new file")
    show.add_argument("--json", action="store_true", help="Emit the answer and citations as JSON")


def handle(args):
    from .local_ontology import (
        build_ontology_search_index,
        import_ontology,
        inspect_ontology,
        list_ontologies,
        search_ontology,
    )
    from .ontology_tools import OntologyTools
    command = args.ontology_command
    if command == "ask":
        from .ontology_answer import read_ontology_answer
        from .ontology_ask import ask_ontology

        destination = args.out or Path("ontology-answers") / uuid.uuid4().hex
        receipt = ask_ontology(
            args.database, collection=args.collection, targets=args.target, question=args.question,
            destination=destination, execute=args.execute, max_rounds=args.max_rounds,
            snapshot_mode=args.snapshot_mode,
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
            proposal_version=args.proposal_version, csv_encoding=args.csv_encoding, csv_columns=args.csv_columns)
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

        def unique_facts(pairs):
            values = dict(pairs)
            if len(values) != len(pairs):
                raise ValueError("Fact IDs must occur once")
            return values

        source = nullcontext(sys.stdin.buffer) if args.facts == Path("-") else args.facts.open("rb")
        with source as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("Fact input exceeds 64 KiB")
        return evaluate_ontology_claim(args.database, collection=args.collection, name=args.name, snapshot_id=args.snapshot_id,
                                       id=args.id, facts=json.loads(raw, object_pairs_hook=unique_facts))
    if command == "status":
        from .ontology_ingest import ontology_ingestion_status
        return ontology_ingestion_status(args.database, args.run_id)
    if command == "recover":
        from .ontology_recovery import recover_ontology_ingestion
        return recover_ontology_ingestion(args.database, args.run_id, expected_snapshot=args.expected_snapshot)
    tools = OntologyTools(args.database, tuple(args.collections))
    if command == "tools":
        return {"status": "complete", "tools": tools.definitions()}
    with args.arguments.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Tool arguments exceed 64 KiB")
    return tools.call(args.tool, json.loads(raw))
