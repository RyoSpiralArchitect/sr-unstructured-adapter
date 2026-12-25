"""Provider-neutral ontology tools bound to one local database by trusted code."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from sqlite3 import Connection

from .local_ontology import (
    GUIDANCE,
    SEARCH_VERIFICATION_MODES,
    _PinnedSearchCache,
    inspect_ontology,
    inspect_ontology_path,
    list_ontologies,
    search_ontology,
)
from .ontology_graph_tools import GRAPH_READS, diagram_text_context, graph_definitions, graph_navigation
from .ontology_route_tools import ROUTE_TOOL, route_definition, route_navigation, validate_route_scenarios
from .relation_agent import RelationEvidenceTools, _failure
from .tables import canonical_json


@dataclass(frozen=True)
class OntologyTools(RelationEvidenceTools):
    """Reuse the host allowlist, argument validator and response-budget contract."""

    include_graphs: bool = field(default=False, kw_only=True)
    route_scenarios: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    _pinned_routes: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _pinned_cache: _PinnedSearchCache | None = field(
        default=None, repr=False, compare=False
    )
    _connect: Callable[[], Connection] | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    def __post_init__(self):
        super().__post_init__()
        if type(self.include_graphs) is not bool:
            raise ValueError("Use a boolean to enable diagram navigation")
        object.__setattr__(self, "route_scenarios", validate_route_scenarios(
            self.route_scenarios, collections=self.collections, include_graphs=self.include_graphs
        ))

    def _prepare_routes(self):
        """Resolve host scenarios once on the question snapshot, before calling a model."""
        if self._connect is None:
            raise ValueError("Scenario preparation requires a pinned view")
        for name, spec in (self.route_scenarios or {}).items():
            result = self.call(ROUTE_TOOL, {"collection": spec["collection"], "scenario": name})
            if result.get("status") != "complete":
                raise ValueError("A host scenario is unavailable on the pinned view")
            self._pinned_routes[name] = result

    def definitions(self):
        collection = {"type": "string", "enum": list(self.collections)}
        name = {"type": "string", "maxLength": 256}
        snapshot = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
        search = {
            "collection": collection,
            "query": {"type": "string", "maxLength": 4096},
            "kind": {"type": "string", "enum": ["all", "claim", "term"]},
            "name": {**name, "type": ["string", "null"]},
            "snapshot_id": {**snapshot, "type": ["string", "null"]},
            "status": {
                "type": ["string", "null"],
                "enum": [None, "asserted", "denied", "unknown", "ambiguous"],
            },
            "modality": {
                "type": ["string", "null"],
                "enum": [
                    None,
                    "descriptive",
                    "required",
                    "permitted",
                    "prohibited",
                    "possible",
                    "hypothetical",
                ],
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": self.max_results},
            "offset": {"type": "integer", "minimum": 0},
            "verification": {
                "type": "string",
                "enum": list(SEARCH_VERIFICATION_MODES),
                "default": "auto",
                "description": "Use canonical to verify every selected ontology in this search, including zero-hit results.",
            },
        }
        inspect = {
            "collection": collection,
            "name": name,
            "snapshot_id": snapshot,
            "kind": {"type": "string", "enum": ["claim", "term"]},
            "id": {"type": "string", "maxLength": 256},
            "vocabulary_offset": {
                "type": "integer",
                "minimum": 0,
                "maximum": 9223372036854775807,
            },
        }
        path = {"collection": collection, "name": name, "snapshot_id": snapshot,
                "path_id": {"type": "string", "maxLength": 256}}
        compare = {
            "collection": collection,
            **{
                f"{side}_{field}": spec
                for side in ("left", "right")
                for field, spec in (
                    ("name", name),
                    ("snapshot_id", snapshot),
                    ("id", {"type": "string", "maxLength": 256}),
                )
            },
        }
        graphs = graph_definitions({"collection": collection, "name": name, "snapshot_id": snapshot}) if self.include_graphs else []
        if self.route_scenarios:
            graphs.append(route_definition(collection, self.route_scenarios))
        return [
            {
                "name": tool,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": fields,
                    "required": required,
                    "additionalProperties": False,
                },
            }
            for tool, description, fields, required in [
                *graphs,
                (
                    "compare_ontology_claims",
                    "Compare two pinned claims with source-local conditions and vocabulary. Differences are candidates, not contradiction or precedence proof; inspect both returned references before citing.",
                    compare,
                    list(compare),
                ),
                (
                    "inspect_ontology_path",
                    "Follow an authored path in hop order. Inspect each returned claim reference for its complete scope, conditions and original evidence before citing.",
                    path,
                    list(path),
                ),
                (
                    "list_ontologies",
                    "List one page of documents and versions. Follow next_list when more documents are needed.",
                    {
                        "collection": collection,
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": self.max_results,
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 2**63 - 1,
                        },
                    },
                    ["collection"],
                ),
                (
                    "search_ontology",
                    "Find candidate claims or vocabulary across the collection with ONE literal substring, e.g. 'approval'. Supply an exact name for document-specific search. Follow next_search for more hits; inspect exact references before citing.",
                    search,
                    ["collection", "query"],
                ),
                (
                    "inspect_ontology",
                    "Read a same-version whole claim with conditions, dissent, exact role anchors and original context, or inspect vocabulary and its uses. vocabulary_review preserves separate declaration notes and review flags scoped by archive.",
                    inspect,
                    [key for key in inspect if key != "vocabulary_offset"],
                ),
            ]
        ]

    def call(self, name, arguments, *, _load_semantics=None):
        if name not in {definition["name"] for definition in self.definitions()}:
            return _failure(
                "unknown_tool",
                "Use a tool from the ontology tool definitions.",
            )
        invalid = self._validate(name, arguments)
        if invalid is not None:
            return invalid
        try:
            if name == ROUTE_TOOL:
                scenario = arguments["scenario"]
                spec = self.route_scenarios[scenario]
                if arguments["collection"] != spec["collection"]:
                    return _failure("collection_not_allowed", "Scenario outside this collection.")
                if scenario in self._pinned_routes:
                    # History compaction must not modify a later call's references.
                    return deepcopy(self._pinned_routes[scenario])
                result = route_navigation(self.database, scenario, spec, connect=self._connect)
            elif name in GRAPH_READS:
                result = graph_navigation(self.database, name, arguments, connect=self._connect)
            elif name == "compare_ontology_claims":
                from .ontology_compare import compare_ontology_claims

                references = [
                    {
                        "collection": arguments["collection"],
                        "kind": "claim",
                        **{
                            field: arguments[f"{side}_{field}"]
                            for field in ("name", "snapshot_id", "id")
                        },
                    }
                    for side in ("left", "right")
                ]
                result = compare_ontology_claims(
                    self.database,
                    left=references[0],
                    right=references[1],
                    include_evidence=False,
                    _connect=self._connect,
                    _load_semantics=_load_semantics,
                )
            elif name == "inspect_ontology_path":
                result = inspect_ontology_path(
                    self.database, _include_evidence=False, _connect=self._connect, _load_semantics=_load_semantics, **arguments
                )
                # The ordered references retain repeated visits. Inspect each distinct
                # claim only once, even when several atoms belong to the same claim.
                unique = {ref["id"]: ref for ref in result["references"]}
                result["inspect"] = [{"name": "inspect_ontology", "arguments": ref} for ref in unique.values()]
            elif name == "list_ontologies":
                result = list_ontologies(
                    self.database,
                    _connect=self._connect,
                    **{"limit": min(10, self.max_results), **arguments},
                )
                if result["has_more"]:
                    result["next_list"] = {
                        "name": name,
                        "arguments": {
                            "collection": arguments["collection"],
                            "limit": result["limit"],
                            "offset": result["offset"] + len(result["entries"]),
                        },
                    }
            elif name == "search_ontology":
                result = search_ontology(
                    self.database,
                    _pinned_cache=self._pinned_cache,
                    _connect=self._connect,
                    _include_selected=False,
                    **{"limit": min(5, self.max_results), **arguments},
                )
                if result["has_more"]:
                    result["next_search"] = {
                        "name": name,
                        "arguments": {
                            **arguments,
                            "limit": result["limit"],
                            "offset": result["offset"] + len(result["hits"]),
                        },
                    }
                for hit in result["hits"]:
                    hit["inspect"] = {
                        "name": "inspect_ontology",
                        "arguments": hit["reference"],
                    }
            else:
                result = inspect_ontology(
                    self.database, _connect=self._connect, _load_semantics=_load_semantics, **arguments
                )
                if self.include_graphs and arguments["kind"] == "claim":
                    diagram_text_context(result["value"])
            result.update(tool=name, tool_contract_version=1, guidance=GUIDANCE)
            size = len(canonical_json(result))
            if size > self.max_response_bytes and name == "inspect_ontology" and arguments["kind"] == "claim":
                # Each qualifier is an exact span in a source record already
                # returned by this claim. Keep all scopes and references.
                compacted = False
                for path in result["value"].get("paths", []):
                    for step in path.get("qualified_steps", []):
                        for qualifier in step["qualifiers"]:
                            compacted |= qualifier.pop("exact", None) is not None
                if compacted:
                    result["value"]["path_qualifier_text"] = (
                        "In source_records, select the record with each qualifier's node_id, then slice its field "
                        "from start to end (half-open Unicode code-point offsets)."
                    )
                    size = len(canonical_json(result))
                    if size > self.max_response_bytes:
                        # Even interval pointers can dominate a claim referenced
                        # by many paths. Keep each path's navigation action and
                        # leave its step pointers to that path's own inspection.
                        for path in result["value"]["paths"]:
                            path.pop("qualified_steps", None)
                        result["value"]["path_qualifier_text"] += (
                            " To retrieve a path's qualifiers, call the inspect action for that path."
                        )
                        size = len(canonical_json(result))
            if size > self.max_response_bytes:
                return _failure(
                    "response_too_large",
                    "No partial scope was returned. Narrow the search or use the trusted local API for a large trace.",
                    response_bytes=size,
                    limit_bytes=self.max_response_bytes,
                )
            return result
        except Exception:
            return _failure(
                "ontology_unavailable",
                "The requested local ontology reference could not be verified. Keep the reference returned by search.",
            )
