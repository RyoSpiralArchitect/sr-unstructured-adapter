"""Rebuild each fixed request, archive the submitted answers and score only read-back claims."""
import argparse
from pathlib import Path

from demo_requirement_extraction import prepare
from requirement_rubric import compare
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_json import loads
from sr_adapter.ontology_question import question_response
from sr_adapter.recovery_requirements import MODEL, requirement_request
from sr_adapter.requirement_archive import read_requirement_archive, write_requirement_archive
from sr_adapter.tables import canonical_json

MODES = ("quote", "passage", "identity")


def read_submission(folder, tag, request):
    """Check a single CLI execution or the earlier flat experiment export."""
    tagged = folder / tag
    flat = [folder / (tag + ext) for ext in (".answer.json", ".receipt.json")]
    cli = tagged.exists()
    if cli:
        if any(p.exists() for p in flat):
            raise ValueError("Ambiguous extraction layout")
        answer = (tagged / "answer.json").read_bytes()
        receipt = loads((tagged / "receipt.json").read_bytes())
        raw = (tagged / "response.json").read_bytes()
        envelope = loads(raw)
        if (type(receipt) is not dict or type(envelope) is not dict or receipt.get("source") != "openai"
                or type(receipt.get("submitted_requests")) is not int or receipt["submitted_requests"] != 1
                or receipt.get("http_status") != 200 or receipt.get("response_sha256") != sha256(raw)
                or (tagged / "request.json").read_bytes() != canonical_json(request["wire"])
                or envelope.get("model") != MODEL or canonical_json(question_response(envelope)) != answer):
            raise ValueError("Mismatched CLI extraction")
    else:
        answer = flat[0].read_bytes()
        receipt = loads(flat[1].read_bytes())
        if (type(receipt) is not dict or receipt.get("tag") != tag or receipt.get("returned_model") != MODEL
                or receipt.get("http") != 200 or receipt.get("outcome") != "completed"):
            raise ValueError("Mismatched experiment receipt")
    if (receipt.get("model") != MODEL or receipt.get("status") != "complete"
            or receipt.get("answer_sha256") != sha256(answer) or receipt.get("request_id") != request["request_id"]
            or receipt.get("wire_sha256") != request["wire_sha256"]):
        raise ValueError("Mismatched or incomplete extraction")
    usage = receipt.get("usage")
    if type(usage) is not dict or (cli and type(envelope.get("usage")) is not dict):
        raise ValueError("Missing extraction usage")
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(key)
        if type(value) is not int or value < 0 or (cli and envelope["usage"].get(key) != value):
            raise ValueError("Missing or inconsistent extraction usage")
    return loads(answer), receipt


def read_inputs(root):
    snapshot = root / "inputs/snapshot"
    # Older bundles store the shared selection once. Current CLI preparation
    # also writes the minimised fields beside each set of frozen requests.
    shared = root / "inputs/fields.json"
    runs, refs = {}, {}
    for mode in MODES:
        folder = root / "live" / mode
        saved = folder / "fields.json"
        fields = loads((saved if saved.exists() else shared).read_bytes())
        if saved.exists() and shared.exists() and canonical_json(fields) != canonical_json(loads(shared.read_bytes())):
            raise ValueError("Conflicting public field selections")
        files = prepare(snapshot, fields, mode=mode)
        if any((folder/k).read_bytes() != v for k, v in files.items()):
            raise ValueError(f"Changed request or scoring reference: {mode}")
        for tag, rubric in loads(files["rubric.json"]).items():
            name = f"{mode}.{tag}"
            spec = loads(files[tag+".spec.json"])
            request = requirement_request(spec)
            answer, receipt = read_submission(folder, tag, request)
            runs[name] = dict(spec=spec, answer=answer,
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
