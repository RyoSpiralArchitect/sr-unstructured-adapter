"""Prepare a bilingual extraction experiment with no rubric or case outputs on the wire.

Inputs are pinned to the public recovery snapshot. Runbooks are authored
experimental controls. The raw workbook and feeds stay private.
"""
from io import BytesIO
import json
from pathlib import Path

from openpyxl import load_workbook

import public_recovery_sources as src
from sr_adapter.knowledge import sha256
from sr_adapter.recovery_requirements import RELATIONS, requirement_document
from sr_adapter.relation_sources import read_source
from sr_adapter.tables import canonical_json

EXAMPLES = src.HOME / "requirements"
GUIDE = {
    "trigger": "Procedure S can be used when event O occurs. Each O is an alternative.",
    "preserves": "Procedure S prohibits changing original condition class or field O, subject to named exceptions.",
    "excepts": "Procedure S specifically excludes field O from its preservation rule.",
    "ceiling": "Procedure S must remain within the specified monetary ceiling O.",
    "applies": "Special procedure S is available in the context of procedure O.",
    "endeavour": "Process S calls for O to the extent practicable.",
    "exempt_from": "Procedure or class S is excepted from obligation O.",
    "grants": "Procedure S itself grants approval O.",
    "reports": "A record S reports event or regime O.",
    "planned_yen": "Record S states the planned amount O in yen.",
    "contract_yen": "Record S states the contract amount O in yen.",
    "dated": "Record S has contract date O.",
}
WAIT = {
    "until": "Entering the contract S must wait until the end of period O.",
    "later_until": "Entering the contract S must also wait for period O if that ends later.",
    "voluntary_until": "Excepted contract class S must still wait until O ends if such a period was announced.",
    "duration": "Period S has precisely duration O.",
    "minimum": "Period S has lower bound O on duration.",
    "starts": "The count for period S includes the day of event O as its first possible day.",
    "excludes": "Working day definition S excludes day class O.",
    "exempt_from": GUIDE["exempt_from"],
    "reported_end": "Release S reports standstill end date O. Use the literal civil date.",
    "scheduled": "Release S gives a future signature date O. Use only the civil date.",
    "signed": "Release S reports an actual signature on O.",
    "carries": "Award S is a carrier of amendment O. See the locator.",
    "holiday": "Calendar division S reports an observed holiday on date O.",
    "reports": GUIDE["reports"],
}
JP = {
    "A2": "第99条の2の随意契約", "A3": "第99条の3の随意契約", "split": "第99条の4の分割契約",
    "direct": "随意契約一般", "consult": "財務大臣への事前協議", "approval": "財務大臣の承認",
    "conditions": "最初に定めた条件一般", "planned_price": "予定価格", "winning": "落札金額",
    "bond": "契約保証金", "performance_deadline": "履行期限", "spec": "仕様",
    "no_bidders": "入札者なし", "repeat_no_winner": "再度の入札でも落札者なし",
    "winner_declines": "落札者が契約を締結しない", "first_no_winner": "初回の入札の落札者なしのみ",
    "apportionable": "分割計算が可能", "applicable_total": "予定価格又は落札金額のうち該当するもの",
    "two_quotes": "二人以上からの見積書徴取", "one_quote": "一社だけの見積り",
    "row6": "公表表6行目 D契約日 G理由 H予定価格 I契約金額", "20000000": "20,000,000 円",
    "19800000": "19,800,000 円", "2026-06-01": "2026年6月1日",
}
UK = {
    "entry": "enter a public contract", "rule1": "section 51(1) prohibition", "mandatory": "mandatory period",
    "other": "other standstill period in award notice", "voluntary": "voluntary standstill period",
    "excepted": "contracts described in subsection (3)", "light": "light touch contract",
    "framework": "awarded under a framework", "8wd": "eight working days", "8cd": "eight calendar days",
    "9wd": "nine working days", "publication": "publication of the contract award notice",
    "following": "day after its publication", "working": "working day", "sat": "Saturday", "sun": "Sunday",
    "any_bank": "bank holiday anywhere in the UK", "all_bank": "bank holiday in all UK regions simultaneously",
}
LOT = {"lot-1": "Lot 1", "lot-2": "Lot 2", "lot-3": "Lot 3", "all-lots": "entire lot register"}
DATES = {d: d for d in ("2025-12-18", "2025-12-31", "2026-01-05", "2026-01-07", "2027-01-04")}
FEED = {
    **LOT, **DATES, "084491-2025": "release 084491-2025", "084481-2025": "release 084481-2025",
    src.UPDATE: "amendment 084418-2025", **{f"award-{i}": f"award {i}" for i in (1, 2, 3)},
}
REGIONS = {v: v for v in ("scotland", "england-and-wales", "northern-ireland")}
SHARED = {
    "register": "登録簿 / register", "file": "案件ファイル / file", "audit": "監査台帳 / audit log",
    "filed-copy": "保管写し / filed copy", "rapid": "特急窓口 / fast desk", "desk": "案件窓口 / local desk",
}
WORK = {
    "ja-work": {
        **SHARED, "first": "仕様担当", "second": "保証担当", "trim-total": "減額手続",
        "restore-ceiling": "上限復元手続", "spec": "仕様の復元", "bond": "保証金の復元",
        "price": "総額の減額", "planned_price": "予定価格の復元", "queue-spec": "仕様キュー",
        "queue-bond": "保証キュー", "ceiling": "上限台帳", "quote": "見積記録",
        "spec_diff": "保持対象の仕様の差異", "bond_diff": "保持対象の保証金の差異",
        "plan_diff": "保持対象の予定価格の差異", "over": "上限超過",
    },
    "en-work": {
        **SHARED, "first": "records specialist", "second": "review specialist",
        "record": "record repair", "review": "review", "queue-record": "record queue",
        "queue-review": "review queue", "open": "open correction", "idle": "waiting only",
    },
    "en-lot": {
        **SHARED, **LOT, "first": "index specialist", "second": "check specialist", "index-3": "reindex Lot 3",
        "check-3": "check Lot 3", "correct": "targeted correction of Lot 3",
    },
}


def _origin(name):
    return {k: src.SOURCES[name][k] for k in ("url", "licence", "retrieved_utc")}


def _fields(name, units):
    return {"name": name, "sha256": src.SOURCES[name]["original_sha256"], "layer": "primary",
            "origin": _origin(name), "units": units}


def minimize(raw):
    """Select only reviewed original fields, before any domain projection."""
    raw = {k: (Path(raw)/k).read_bytes() for k in src.SOURCES}
    if any(sha256(raw[k]) != v["original_sha256"] for k, v in src.SOURCES.items()):
        raise ValueError("Raw input digest differs from original snapshot")
    src._verify(src.project(raw))
    book = load_workbook(BytesIO(raw["jp-award.xlsx"]), read_only=True, data_only=True)
    try:
        sheet = book.worksheets[0]
        if {cell: sheet[cell].value for cell in HEADERS} != HEADERS:
            raise ValueError("Unexpected original workbook headers")
        workbook = [{"locator": {"sheet": 1, "cell": cell},
                     "text": sheet[cell].value.date().isoformat() if cell == "D6" else str(sheet[cell].value)}
                    for cell in ("D6", "G6", "H6", "I6")]
    finally:
        book.close()
    release = next(r for r in src._releases(raw["notice.json"]) if r["id"] == src.UPDATE)
    notices = [{"locator": {"release": src.UPDATE, "award": a["id"], "relatedLots": a["relatedLots"],
                            "amendment": m["id"], "field": "description"}, "text": m["description"]}
               for a in release["awards"] for m in a["amendments"] if m["id"] == src.UPDATE]
    notices.append({"locator": {"release": src.UPDATE, "field": "tender.specialRegime"},
                    "text": release["tender"]["specialRegime"][0]})
    hours = []
    for r in src._releases(raw["hour.json"]):
        if r["id"] not in ("084491-2025", "084481-2025"):
            continue
        award, = r["awards"]
        timestamp, = [m["dueDate"] for m in award["milestones"] if m["type"] == "futureSignatureDate"]
        for field, date in [("standstillPeriod.endDate", award["standstillPeriod"]["endDate"]),
                            ("milestones[type=futureSignatureDate].dueDate", timestamp)]:
            hours.append({"locator": {"release": r["id"], "award_index": 0, "field": field}, "text": date})
    return {"jp-award.xlsx": workbook, "notice.json": notices, "hour.json": hours}


FIELDS_ID = "7c76cbd49360c7392d84693098cf4d77e42e7b5f5b83b0afd478b6ae7f3303a1"
# Source captions from the same pinned sheet, checked against D4/G4/H4/I4.
HEADERS = {"D4": "契約を締結した日", "G4": "随意契約によることとした会計法令の根拠条文及び理由（企画競争又は公募）",
           "H4": "予定価格", "I4": "契約金額"}


def experiments(snapshot, fields, *, mode):
    """Each run has its own term namespace, layer and legislation revision."""
    snapshot = Path(snapshot)
    src.load_snapshot(snapshot)
    if sha256(canonical_json(fields)) != FIELDS_ID:
        raise ValueError("Selected release and workbook fields differ from the reviewed fixture")

    def law(name):
        reading = read_source((snapshot/name).read_bytes(), name, xml_selectors=src.SOURCES[name]["selectors"])
        return requirement_document(reading, layer="primary", origin=_origin(name))

    def spec(docs, terms, rules):
        return {"documents": docs, "terms": terms, "relations": {**RELATIONS, **rules}, "mode": mode}

    days = json.loads((snapshot/"uk-days.json").read_bytes())
    units = [{"locator": {"division": k, "events_index": n, "field": "date"}, "text": v["date"]}
             for k, region in days.items() for n, v in enumerate(region["events"])
             if v["date"] == "2027-01-04"]
    if mode == "passage":
        fields = json.loads(canonical_json(fields))
        for row in fields["jp-award.xlsx"]:
            header = row["locator"]["cell"][0] + "4"
            row["locator"].update(header_cell=header, header=HEADERS[header])
        for row in fields["notice.json"]:
            loc = row["locator"]
            if "amendment" in loc:
                loc["path"] = f"awards[id={loc['award']}].amendments[id={loc['amendment']}].description"
        for row in units:
            loc = row["locator"]
            event = days[loc["division"]]["events"][loc["events_index"]]
            loc.update(dataset="www.gov.uk/bank-holidays.json", title=event["title"], notes=event["notes"])
    controls = {key: SHARED[key] for key in ("rapid", "desk", "register", "audit")}
    result = {
        "ja-source": spec([law("jp-rules.xml"), _fields("jp-award.xlsx", fields["jp-award.xlsx"])],
                          {**JP, **controls}, GUIDE),
        "en-2025": spec([law("uk-2025-51.xml"), law("uk-2025-123.xml"), _fields("notice.json", fields["notice.json"]),
                         _fields("hour.json", fields["hour.json"])], {**UK, **controls, **FEED}, WAIT),
        "en-2026": spec([law("uk-2026-51.xml"), law("uk-2026-123.xml"), _fields("uk-days.json", units)],
                        {**UK, **controls, **REGIONS, **DATES}, WAIT),
    }
    for tag, terms in WORK.items():
        file = EXAMPLES / (tag+".txt")
        reading = read_source(file.read_bytes(), file.name)
        doc = requirement_document(reading, layer="operations", origin={"simulation": True})
        result[tag] = spec([doc], terms, {})
    return result


IDENTITY = {
    "prefixes": {"award": "award-", "amendment": "", "release": ""},
    "roles": {"carries": {"s": "award", "o": "amendment"}, "affects": {"s": "amendment"},
              "scheduled": {"s": "release"}, "reported_end": {"s": "release"},
              "reports": {"s": "release"}, "signed": {"s": "release"}},
}


def identity_experiments(snapshot, fields):
    """Repeat the collision cohort once, alongside an authored adversarial control."""
    primary = experiments(snapshot, fields, mode="passage")["en-2025"]
    primary["identity"] = IDENTITY
    rows = [
        ("M-1", "1", "Only Lot 2 changes in this amendment. Lot 1 remains unchanged."),
        ("M-1", "3", "Only Lot 2 changes in this amendment. Lot 1 remains unchanged."),
        ("M-2", "2", "Lot 3 alone is affected. There is no change for Lot 2."),
        ("M-3", "1", "The affected lot has not been identified. This record alone gives no lot scope."),
        ("M-4", "1", "Lot 1 and Lot 3 change. No changes have been made to Lot 2."),
    ]
    units = [{"locator": {"award": award, "amendment": amendment, "release": "batch",
                          "field": "description", "relatedLots": [award]}, "text": text}
             for amendment, award, text in rows]
    terms = {**LOT, **{f"award-{i}": f"award {i}" for i in (1, 2, 3)},
             **{f"M-{i}": f"amendment M-{i}" for i in (1, 2, 3, 4)}, "batch": "release batch"}
    control = {
        "documents": [{"layer": "scenario", "name": "counter.json", "origin": {"simulation": True},
                       "sha256": sha256(canonical_json(units)), "units": units}],
        "relations": {k: primary["relations"][k] for k in ("carries", "affects")}, "terms": terms,
        "mode": "passage", "identity": {**IDENTITY, "roles": {
            k: IDENTITY["roles"][k] for k in ("carries", "affects")}},
    }
    return {"en-2025": primary, "counter-lots": control}
