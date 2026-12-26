"""Rebuild each fixed request, archive the submitted answers and score only read-back claims."""
import argparse
import json
from pathlib import Path

from demo_requirement_extraction import prepare
from requirement_rubric import compare
from sr_adapter.knowledge import sha256
from sr_adapter.recovery_requirements import MODEL, requirement_request
from sr_adapter.requirement_archive import read_requirement_archive, write_requirement_archive
from sr_adapter.tables import canonical_json

MODES = ("quote", "passage", "identity")


def read_inputs(root):
    snapshot = root / "inputs/snapshot"
    fields = json.loads((root / "inputs/fields.json").read_bytes())
    runs, refs = {}, {}
    for mode in MODES:
        folder = root / "live" / mode
        files = prepare(snapshot, fields, mode=mode)
        if any((folder/k).read_bytes() != v for k, v in files.items()):
            raise ValueError(f"Changed request or scoring reference: {mode}")
        for tag, rubric in json.loads(files["rubric.json"]).items():
            name = f"{mode}.{tag}"
            answer = (folder/(tag+".answer.json")).read_bytes()
            receipt = json.loads((folder/(tag+".receipt.json")).read_bytes())
            spec = json.loads(files[tag+".spec.json"])
            request = requirement_request(spec)
            if (receipt["tag"] != tag or receipt["returned_model"] != MODEL or receipt["model"] != MODEL
                    or receipt["status"] != "complete" or receipt["http"] != 200 or receipt["outcome"] != "completed"
                    or receipt["answer_sha256"] != sha256(answer) or receipt["request_id"] != request["request_id"]
                    or receipt["wire_sha256"] != request["wire_sha256"]):
                raise ValueError("Mismatched or incomplete extraction")
            runs[name] = dict(spec=spec, answer=json.loads(answer),
                              request_id=request["request_id"], provenance=receipt)
            refs[name] = rubric
    return runs, refs


def score(archive, refs):
    rows = {name: compare(result, refs[name]) for name, result in archive["checked"].items()}
    summary = {}
    for stage in (*MODES, "combined"):
        names = [k for k in rows if k.startswith(stage + ".")]
        if stage == "combined":
            # Deliberately separate the selective follow-up from both full passes.
            names = [k for k in rows if k.startswith("passage.") and k != "passage.en-2025"] + ["identity.en-2025"]
        metrics = ("expected", "proposed", "anchored", "unique", "strict", "scoped", "semantic_edges")
        values = {k: sum(rows[tag][k] for tag in names) for k in metrics}
        tokens = {k: sum(archive["runs"][n]["provenance"]["usage"][k] for n in names)
                  for k in ("input_tokens", "output_tokens", "total_tokens")}
        by_layer = {}
        for name in names:
            layer, = {v["layer"] for v in archive["checked"][name]["units"].values()}
            item = by_layer.setdefault(layer, {"strict": 0, "expected": 0})
            for k in item:
                item[k] += rows[name][k]
        summary[stage] = {**values, "layers": by_layer, "usage": tokens, "runs": names}
    return {"archive_id": archive["archive_id"], "runs": rows, "summary": summary}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    runs, refs = read_inputs(opts.root)
    opts.output.mkdir(parents=True, exist_ok=False)
    db = opts.output / "requirements.sqlite"
    pin = write_requirement_archive(db, runs)
    result = score(read_requirement_archive(db, expected_id=pin), refs)
    (opts.output / "score.json").write_bytes(canonical_json(result))
    print(pin)
    for key, values in result["summary"].items():
        print(key, values["strict"], "/", values["expected"], values["usage"]["total_tokens"])


if __name__ == "__main__":
    main()
