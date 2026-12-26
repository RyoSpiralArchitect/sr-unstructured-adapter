"""Offline replay of the 27 recorded requests from selected inputs and saved answers only."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

from confirm_requirement_cases import freeze as confirmation
from demo_requirement_extraction import prepare
from public_recovery_sources import SOURCES
from public_rule_choices import freeze as choices
from sr_adapter.recovery_study import read_recovery_study

HERE = Path(__file__).resolve().parent


def replay(source, output, pin):
    """Ignore precomputed answers in SQLite, all prior scores and generated result files."""
    if not pin:
        raise ValueError("Supply the independent study ID")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = output/"inputs/snapshot"
    snapshot.mkdir(parents=True)
    for name in ("facts.json", "uk-days.json", *(k for k in SOURCES if k.endswith(".xml"))):
        shutil.copyfile(source/"inputs/snapshot"/name, snapshot/name)
    for name in ("fields.json", "confirm-fields.json"):
        shutil.copyfile(source/"inputs"/name, output/"inputs"/name)
    fields = json.loads((output/"inputs/fields.json").read_bytes())
    for mode in ("quote", "passage", "identity", "confirmation", "choices", "scoped"):
        if mode == "confirmation":
            files = confirmation(output)
        elif mode in ("choices", "scoped"):
            files = choices(output, scoped=mode == "scoped")
        else:
            files = prepare(snapshot, fields, mode=mode)
        original, target = source/"live"/mode, output/"live"/mode
        target.mkdir(parents=True)
        for name, body in files.items():
            if (original/name).read_bytes() != body:
                raise ValueError(f"Changed frozen input {mode}/{name}")
            (target/name).write_bytes(body)
        for tag in json.loads(files["plan.json"])["order"]:
            for suffix in (".answer.json", ".receipt.json"):
                shutil.copyfile(original/(tag+suffix), target/(tag+suffix))

    def run(name, *args):
        env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN"))}
        subprocess.run([sys.executable, "-B", HERE/(name+".py"), output, *args], env=env, check=True)

    run("score_requirements", output/"evidence")
    run("confirm_requirement_cases", "--score", output/"confirmation")
    run("public_rule_choices", "--score", output/"choices")
    run("public_rule_choices", "--scoped", "--score", output/"scoped")
    run("replay_requirements", output/"planning")
    run("demo_requirement_schedules", output/"scheduling")
    run("demo_recovery_study", output)
    report = read_recovery_study(output/"study.sqlite", expected_id=pin)
    return {k: report[k] for k in ("archive_id", "runs", "cases", "controls", "schedules")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Saved public trial with inputs/ and live/")
    parser.add_argument("destination", type=Path, help="Fresh output folder")
    parser.add_argument("--study-id", required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.source, args.destination, args.study_id), sort_keys=True))
