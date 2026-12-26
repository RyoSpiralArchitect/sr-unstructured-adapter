"""Rebuild the small factual fixture or attach local primary XML to a replay.

Use --fetch only for the ten URLs in the shipped manifest. No unfiltered
procurement response, supplier, contact or request credential is exported.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

import httpx
from openpyxl import load_workbook

from sr_adapter.knowledge import sha256
from sr_adapter.legislation import extract_legislation
from sr_adapter.tables import canonical_json
from sr_adapter.working_days import uk_bank_holidays

HOME = Path(__file__).resolve().parents[1] / "examples" / "public-recovery"
SOURCES = json.loads((HOME / "sources.json").read_bytes())
SNAPSHOT = "19171ba117870401b5a569f11ac2c02eef1071557e5975881ea42f83eddb94b8"
OCID = "ocds-h6vhtk-058c6d"
UPDATE = "084418-2025"
OGL = "www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
HOSTS = {"laws.e-gov.go.jp", "www.digital.go.jp", "www.legislation.gov.uk",
         "www.find-tender.service.gov.uk", "www.gov.uk"}


def _award(data):
    book = load_workbook(BytesIO(data), data_only=True, read_only=True)
    try:
        row = next(book.worksheets[0].iter_rows(min_row=6, max_row=6, values_only=True))
        reason = "".join(unicodedata.normalize("NFKC", row[6]).split())
        if not ("再度の入札をしても落札者がなかった" in reason and "会計令99条の2" in reason):
            raise ValueError("Unreviewed Japanese procurement basis")
        return {"sheet": 1, "cells": ["D6", "G6", "H6", "I6"], "contract_date": row[3].date().isoformat(),
                "basis": "article-99_2-1", "event": "repeat_no_winner",
                "planned_yen": row[7], "contract_yen": row[8]}
    finally:
        book.close()


def _releases(data):
    package = json.loads(data)
    if package["license"] not in ("http://" + OGL, "https://" + OGL) or package.get("links", {}).get("next"):
        raise ValueError("Require one complete OGL release package")
    rows = package["releases"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate release IDs")
    return sorted(rows, key=lambda r: r["id"])


def _measurements(data):
    rows = []
    for release in _releases(data):
        tender = release.get("tender", {})
        awards = []
        for award in release.get("awards", []):
            # The release ID plus the array index is sufficient, including
            # legacy records without structured dates or public lot IDs.
            signatures = [m.get("dueDate") for m in award.get("milestones", [])
                          if m["type"] == "futureSignatureDate"]
            awards.append({"above": award.get("aboveThreshold"), "signature": signatures,
                           "until": award.get("standstillPeriod", {}).get("endDate")})
        rows.append({"id": release["id"], "date": release["date"], "tags": release["tag"],
                     "basis": tender.get("legalBasis", {}).get("id"), "method": tender.get("procurementMethod"),
                     "regimes": tender.get("specialRegime", []), "awards": awards})
    return rows


def amendment_scope(awards, release_id):
    """A deliberately narrow, reviewed wording. Unrecognised variants stay unresolved.

    Record exact carrier IDs independently of the lot named by the sentence.
    Do not turn 'midnight' into an unambiguous timestamp.
    """
    carriers, lots, texts = set(), set(), set()
    for award in awards:
        lots.update(award["relatedLots"])
        for amendment in award.get("amendments", []):
            if amendment["id"] == release_id:
                carriers.add(award["id"])
                texts.add(amendment["description"])
    result = {"carriers": sorted(carriers), "target_lot": None}
    if len(texts) != 1:
        return result
    sentence = texts.pop()
    match = re.fullmatch(r"The end of standstill date for Lot ([1-9][0-9]*) will now be "
                         r"midnight 18th December 2025\.", sentence)
    if match and match[1] in lots:
        result.update(target_lot=match[1], reported_date="2025-12-18", time_ambiguous=True,
                      text_sha256=sha256(sentence.encode()))
    return result


def _unique_field(records, key, value):
    """The pinned notice has exactly one value per ID. Never drop a row."""
    result = {}
    for row in records:
        if row[key] in result:
            raise ValueError(f"Duplicate {key} in public notice projection requires review")
        result[row[key]] = row[value]
    return result


def _notice(data):
    releases = _releases(data)
    if any(r["ocid"] != OCID for r in releases):
        raise ValueError("Unrelated procurement")
    index = {r["id"]: r for r in releases}
    change, prior, later = (index[key] for key in (UPDATE, "078613-2025", "030046-2026"))
    mapped = _unique_field(change["awards"], "id", "relatedLots")
    if mapped != _unique_field(prior["awards"], "id", "relatedLots"):
        raise ValueError("Changed award-to-lot mapping needs review")
    return {"ocid": OCID, "release": UPDATE, "regimes": change["tender"]["specialRegime"],
            "published": prior["date"], "amended": change["date"], "award_lots": mapped,
            "amendment": amendment_scope(change["awards"], UPDATE),
            "before": next(row for row in _measurements(data) if row["id"] == prior["id"]),
            "after": next(row for row in _measurements(data) if row["id"] == UPDATE),
            "observed_later": {"release": later["id"], "published": later["date"],
                               "dates_signed": _unique_field(later["contracts"], "awardID", "dateSigned")}}


def _xml(name, data):
    source = SOURCES[name]
    if sha256(data) != source["original_sha256"]:
        raise ValueError(f"Changed primary source {name}. Review before updating pins.")
    return extract_legislation(data, selectors=source["selectors"])


def project(raw):
    """Build the data-only fixture. XML passages can be reopened independently."""
    result = {}
    for name, source in SOURCES.items():
        data = raw[name]
        if name in ("day.json", "hour.json", "notice.json"):
            # Package publication times vary. Pin only the selected release facts.
            result[name] = _notice(data) if name == "notice.json" else _measurements(data)
        elif "selectors" in source:
            document = _xml(name, data)
            result[name] = {k: v for k, v in document.items() if k != "passages"}
        elif sha256(data) != source["original_sha256"]:
            raise ValueError(f"Changed input {name}")
        elif name == "jp-award.xlsx":
            result[name] = _award(data)
        elif name == "uk-days.json":
            result[name] = uk_bank_holidays(data)
        else:
            raise ValueError("Unexpected source")
    return result


def _verify(facts):
    if sha256(canonical_json([SOURCES, facts])) != SNAPSHOT:
        raise ValueError("Public snapshot differs from the reviewed projections")


def load_snapshot(directory=None):
    folder = Path(directory) if directory else HOME
    facts = json.loads((folder / "facts.json").read_bytes())
    _verify(facts)
    evidence = {}
    for name, source in SOURCES.items():
        if directory and "selectors" in source:
            document = _xml(name, (folder / name).read_bytes())
            if document["selection_id"] != facts[name]["selection_id"]:
                raise ValueError("Passage identity mismatch")
            for loc, body in document["passages"].items():
                evidence[name + ":" + loc] = {"source": source, "locator": loc, **body}
        elif "selectors" in source:
            for loc in source["selectors"]:
                evidence[name + ":" + loc] = {"source": source, "locator": loc, "text_opened": False}
        elif name == "uk-days.json" and directory:
            if uk_bank_holidays((folder / name).read_bytes()) != facts[name]:
                raise ValueError("Calendar does not match its projection")
        evidence[name] = {"source": source, "selected_sha256": sha256(canonical_json(facts[name]))}
    return facts, evidence


def _get(url):
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc not in HOSTS:
        raise ValueError("Unsupported public data URL")
    with httpx.stream("GET", url, timeout=35, follow_redirects=False) as response:
        response.raise_for_status()
        data = bytearray()
        for part in response.iter_bytes():
            data.extend(part)
            if len(data) > 8 * 1024 * 1024:
                raise ValueError("Public input larger than expected")
    return bytes(data)


def snapshot(dest, local=None):
    _verify(json.loads((HOME / "facts.json").read_bytes()))
    raw = {name: (local / name).read_bytes() if local else _get(s["url"]) for name, s in SOURCES.items()}
    facts = project(raw)
    _verify(facts)
    dest.mkdir(parents=True, exist_ok=False)
    for name in SOURCES:
        if name.endswith(".xml") or name == "uk-days.json":
            (dest / name).write_bytes(raw[name])
    (dest / "facts.json").write_bytes(canonical_json(facts) + b"\n")
    (dest / "retrieved-sha256.json").write_bytes(canonical_json({k: sha256(v) for k, v in raw.items()}) + b"\n")
    load_snapshot(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true", help="Use the pinned public HTTPS endpoints")
    group.add_argument("--from-dir", type=Path, help="Private working directory of original responses")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    snapshot(args.destination, args.from_dir)
    print(SNAPSHOT)
