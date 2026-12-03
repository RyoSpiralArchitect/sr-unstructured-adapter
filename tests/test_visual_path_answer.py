"""Offline path citations keep each visual hop's own label, region and original image."""
import json

from sr_adapter.local_ontology import import_ontology, inspect_ontology, inspect_ontology_path
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.relation_dataset_store import export_relation_dataset, export_relation_semantics, verify_relation_dataset
from test_relation_dataset import source as source, visual as visual
from test_semantic_paths import path_declaration


def test_saved_visual_path_keeps_each_cited_item_and_restores_original(source, visual, tmp_path):
    base, semantic, database = tmp_path / "base", tmp_path / "semantic", tmp_path / "local.sqlite"
    export_relation_dataset([visual], base, profile="visual")
    dataset = verify_relation_dataset(base)
    overlay = path_declaration(dataset)
    export_relation_semantics(base, semantic, overlay=overlay)
    imported = import_ontology(semantic, database)
    route = inspect_ontology_path(database, collection="default", name=source.name,
                                  snapshot_id=imported["snapshot_id"], path_id="p")
    run = tmp_path / "run"
    run.mkdir()
    inspections = [inspect_ontology(database, **ref) for ref in route["references"]]
    (run / "inspections.json").write_text(json.dumps(inspections))
    (run / "receipt.json").write_text(json.dumps({
        "version": 1, "status": "complete", "linked_citations": route["references"]}))
    original = source.read_bytes()
    source.unlink()

    catalog = {s["node_id"]: s["record"] for s in route["value"]["source_records"]}
    results = read_ontology_answer(run)["citations"]
    assert len(results) == 2
    for step, citation in zip(route["value"]["steps"], results):
        passage, = citation["passages"]
        item_id, = set(step["evidence_node_ids"])
        row = catalog[item_id]
        assert passage["node_id"] == item_id and passage["item_id"] == row["item_id"]
        assert passage["text"] == row["label"] and passage["reading_status"] == row["reading_status"]
        assert passage["location"] == {"page_label": row["page_label"],
                                       "box": {k: row[k] for k in ("x0", "y0", "x1", "y1")}}
        restored = tmp_path / f"retrieved-{citation['number']}.png"
        read_ontology_answer(run, citation=citation["number"], database=database, source_out=restored)
        assert restored.read_bytes() == original
