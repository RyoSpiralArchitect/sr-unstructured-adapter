"""One prespecified repeat of the selected six requests, plus unused public fields.

The added records probe equality, ambiguous dashes and missing fields. They
do not create new rights, scenarios or timings. Source subsets only.
"""
from io import BytesIO
import json
from pathlib import Path

from openpyxl import load_workbook

from requirement_rubric import compare, reference
from requirement_sources import (
    GUIDE, HEADERS, IDENTITY, WAIT, _fields, experiments, identity_experiments, src,
)
from sr_adapter.knowledge import sha256
from sr_adapter.recovery_requirements import MODEL, requirement_request
from sr_adapter.requirement_archive import read_requirement_archive, write_requirement_archive
from sr_adapter.tables import canonical_json

EXTRA_ORDER = ["ja-rows", "en-rows"]
DAYS = ("084104-2025", "084119-2025", "084126-2025")
HOUR = ("084439-2025", "084443-2025", "084444-2025")


def extra_fields(raw):
    """New field selections of the original frozen files. Never export entire records."""
    selected = {}
    for name in ("jp-award.xlsx", "hour.json", "day.json"):
        data = (Path(raw)/name).read_bytes()
        if sha256(data) != src.SOURCES[name]["original_sha256"]:
            raise ValueError("Extra field source changed")
        units = []
        if name == "jp-award.xlsx":
            book = load_workbook(BytesIO(data), read_only=True, data_only=True)
            try:
                sheet = book.worksheets[0]
                for i in range(7, 15):
                    for col in "DHI":
                        key, header = f"{col}{i}", col+"4"
                        value = sheet[key].value
                        if sheet[header].value != HEADERS[header]:
                            raise ValueError("Unexpected column header")
                        units.append({"locator": {"sheet": 1, "row": i, "cell": key,
                                                 "header_cell": header, "header": HEADERS[header]},
                                      "text": value.date().isoformat() if col == "D" else str(value)})
            finally:
                book.close()
        else:
            lookup = {r["id"]: r for r in src._releases(data)}
            for release in (HOUR if name == "hour.json" else DAYS):
                award, = lookup[release]["awards"]
                source = {"release": release, "award_index": 0}
                if name == "day.json":
                    keys = ["standstillPeriod", "milestones"]
                    subset = {k: award[k] for k in keys if k in award}
                    if subset:
                        raise ValueError("Missing-field control changed")
                    units.append({"locator": {**source, "projected_keys": keys}, "text": "{}"})
                else:
                    when, = [m["dueDate"] for m in award["milestones"] if m["type"] == "futureSignatureDate"]
                    for k, value in [("standstillPeriod.endDate", award["standstillPeriod"]["endDate"]),
                                     ("milestones[type=futureSignatureDate].dueDate", when)]:
                        units.append({"locator": {**source, "field": k}, "text": value})
        selected[name] = units
    return selected


EXTRA_ID = "75e2318498fd419d7256340d55bc2268def0724345dc66e562b2e092c69215a2"


def confirmations(root):
    snapshot = root / "inputs/snapshot"
    fields = json.loads((root / "inputs/fields.json").read_bytes())
    extra = json.loads((root / "inputs/confirm-fields.json").read_bytes())
    if sha256(canonical_json(extra)) != EXTRA_ID:
        raise ValueError("Unexpected extra field projections")
    specs = experiments(snapshot, fields, mode="passage")
    specs["en-2025"] = identity_experiments(snapshot, fields)["en-2025"]
    for k, spec in specs.items():
        source = "identity" if k == "en-2025" else "passage"
        if canonical_json(requirement_request(spec)["wire"]) != (root/"live"/source/(k+".request.json")).read_bytes():
            raise ValueError(f"Changed confirmation request {k}")
    jp = extra["jp-award.xlsx"]
    ja_terms = {"0": "0 円", **{f"row{i}": f"公表表{i}行目" for i in range(7, 15)},
                **{u["text"]: u["text"] for u in jp if u["text"] != "ー"}}
    ja_fields = {"D": "dated", "H": "planned_yen", "I": "contract_yen"}
    specs["ja-rows"] = {
        "documents": [_fields("jp-award.xlsx", jp)], "terms": ja_terms, "mode": "passage",
        "relations": {k: GUIDE[k] for k in ja_fields.values()},
        "identity": {"prefixes": {"row": "row"}, "roles": {p: {"s": "row"} for p in ja_fields.values()}},
    }
    en = extra["hour.json"]
    en_codes = ("scheduled", "reported_end", "signed")
    specs["en-rows"] = {
        "documents": [_fields("hour.json", en), _fields("day.json", extra["day.json"])],
        "terms": {**{k: f"release {k}" for k in DAYS + HOUR},
                  **{r["text"][:10]: r["text"][:10] for r in en}, "2026-01-05": "2026-01-05"},
        "relations": {k: WAIT[k] for k in en_codes}, "mode": "passage",
        "identity": {"prefixes": {"release": ""}, "roles": {p: IDENTITY["roles"][p] for p in en_codes}},
    }
    refs = reference()
    # The extra tests have an independent source column/record oracle,
    # with one dash and three empty structured projections left unasserted.
    refs["ja-rows"] = [{"s": f"row{7 + i//3}", "p": ("dated", "planned_yen", "contract_yen")[i % 3],
                        "o": r["text"], "units": [f"U{i+1:03}"], "cues": [r["text"]]}
                       for i, r in enumerate(jp) if r["text"] != "ー"]
    refs["en-rows"] = [{"s": HOUR[i//2], "p": "scheduled" if i % 2 else "reported_end", "o": r["text"][:10],
                        "units": [f"U{i+1:03}"], "cues": [r["text"][:10]]} for i, r in enumerate(en)]
    controls = {"ja-rows": [["row12", "planned_yen"]],
                "en-rows": [[k, p] for k in DAYS for p in ("reported_end", "scheduled")]}
    return specs, refs, controls


def freeze(root):
    specs, refs, controls = confirmations(root)
    result = {"rubric.json": canonical_json(refs), "abstentions.json": canonical_json(controls)}
    for tag, spec in specs.items():
        result[tag+".spec.json"] = canonical_json(spec)
        result[tag+".request.json"] = canonical_json(requirement_request(spec)["wire"])
    result["plan.json"] = canonical_json({
        "order": list(specs), "model": MODEL, "automatic_retries": 0, "snapshot": src.SNAPSHOT,
        "mode": "confirmation", "repeated": list(specs)[:-2], "unused": EXTRA_ORDER,
        "sha256": {k: sha256(v) for k, v in result.items()},
    })
    return result


def assess(root, output):
    runs, refs = {}, {}
    folder = root / "live/confirmation"
    frozen = freeze(root)
    if any((folder/k).read_bytes() != data for k, data in frozen.items()):
        raise ValueError("Confirmation inputs were changed")
    for key, ref in json.loads(frozen["rubric.json"]).items():
        spec = json.loads(frozen[key+".spec.json"])
        req = requirement_request(spec)
        body = (folder/(key+".answer.json")).read_bytes()
        event = json.loads((folder/(key+".receipt.json")).read_bytes())
        if (event["tag"] != key or event["status"] != "complete" or event["returned_model"] != MODEL
                or event["wire_sha256"] != req["wire_sha256"] or event["request_id"] != req["request_id"]
                or event["answer_sha256"] != sha256(body) or event["outcome"] != "completed" or event["http"] != 200):
            raise ValueError("Invalid confirmation receipt")
        name = ("identity." if key == "en-2025" else "passage.") + key
        runs[name] = dict(spec=spec, answer=json.loads(body), request_id=req["request_id"], provenance=event)
        refs[name] = ref
    pin = write_requirement_archive(output/"requirements.sqlite", runs)
    archive = read_requirement_archive(output/"requirements.sqlite", expected_id=pin)
    scores = {k: compare(v, refs[k]) for k, v in archive["checked"].items()}
    held = {}
    for key, pairs in json.loads(frozen["abstentions.json"]).items():
        claims = archive["runs"]["passage."+key]["answer"]["claims"]
        held[key] = {s+" "+p: not any(isinstance(c, dict) and (c.get("s"), c.get("p")) == (s, p) for c in claims)
                     for s, p in pairs}
    return {"archive_id": pin, "scores": scores, "held": held,
            "tokens": {k: sum(r["provenance"]["usage"][k] for r in runs.values())
                       for k in ("input_tokens", "output_tokens", "total_tokens")}}



def check_repeat(root, score, out):
    from replay_requirements import EvidenceGap, Supported, _uk, replay
    from sr_adapter.requirement_archive import compare_requirement_runs

    prior = root / "evidence"
    left = json.loads((prior/"score.json").read_bytes())["archive_id"]
    db, right = out/"requirements.sqlite", score["archive_id"]
    diff = {}
    for name in score["scores"]:
        if name.split(".")[1] not in EXTRA_ORDER:
            diff[name] = compare_requirement_runs(prior/"requirements.sqlite", db, left_id=left,
                                                   right_id=right, run_id=name)
    results, _ = replay(db, right, root/"inputs/snapshot", stages_to_check=("combined",))
    # Post-hoc sensitivity probe, kept outside all original denominators.
    # The original 2025 signing question was already held. A separate
    # hypothetical voluntary period actually needs the missing start rule.
    calendar = src.load_snapshot(root/"inputs/snapshot")[0]["uk-days.json"]
    context = {"basis": "framework", "publication_day": "2025-12-18", "supplied_days": 8, "notice": None}
    probe = {}
    for label, file, pin in (("original", prior/"requirements.sqlite", left), ("repeat", db, right)):
        rows = read_requirement_archive(file, expected_id=pin)["checked"]["identity.en-2025"]
        facts = Supported(rows, reference()["en-2025"])
        try:
            _, gates, _, _ = _uk(facts, context, calendar, open_correction=False)
            probe[label] = {"status": "simulated", **gates}
        except EvidenceGap as exc:
            probe[label] = {"status": "hold", "reason": str(exc)}
    return {"diff": diff, "replay": results, "sensitivity": {"hypothetical": context, "result": probe}}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.prepare:
        items = freeze(args.root)
        args.prepare.mkdir(parents=True, exist_ok=False)
        for name, data in items.items():
            (args.prepare/name).write_bytes(data)
        print(sha256(items["plan.json"]), "0 requests sent")
    else:
        args.score.mkdir(parents=True, exist_ok=False)
        result = assess(args.root, args.score)
        (args.score/"score.json").write_bytes(canonical_json(result))
        repeated = check_repeat(args.root, result, args.score)
        (args.score/"repeat.json").write_bytes(canonical_json(repeated))
        print(result["archive_id"], repeated["replay"]["stages"]["combined"]["counts"])


if __name__ == "__main__":
    main()
