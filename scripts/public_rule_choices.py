"""Independent modality and scope challenge on additional provisions of the same public XML."""
import argparse
import json
from pathlib import Path

from requirement_rubric import _reference
from requirement_sources import UK, WAIT, _origin, src
from sr_adapter.knowledge import sha256
from sr_adapter.recovery_requirements import MODEL, RELATIONS, requirement_document, requirement_request
from sr_adapter.relation_sources import read_source
from sr_adapter.requirement_archive import read_requirement_archive, write_requirement_archive
from sr_adapter.requirement_review import checked_rubric, compare
from sr_adapter.tables import canonical_json

JP = {
    "tender": "入札による一般競争", "publish": "入札の公告", "gazette": "官報による公告",
    "newspaper": "新聞紙による公告", "posting": "掲示による公告", "other": "その他の公告方法",
    "email": "電子メールによる個別通知", "normal": "通常の公告", "urgent": "急を要する場合",
    "ten": "入札期日の前日から起算して少なくとも十日前", "shorten": "公告期間の五日までの短縮",
    "opening": "開札", "bidder": "入札者の立会い", "absent": "開札に入札者が立ち会わない場合",
    "staff": "入札事務に関係のない職員の立会い", "insider": "入札事務に関係する職員の立会い",
    "tie": "落札となるべき同価の入札者が二人以上の場合", "lot": "直ちに当該入札者にくじを引かせて決定",
    "refusal": "同価の入札者のうちくじを引かない者がある場合",
    "substitute": "代わりに入札事務に関係のない職員にくじを引かせる", "redraw": "無条件の再抽選",
}
EN = {
    **UK, "urgent-41": "section 41 under Schedule 5 paragraph 13",
    "life-41": "section 41 by reference to regulations under section 42",
    "private-41": "award by a private utility under section 41",
    "private-43": "award by a private utility under section 43",
    "any-41": "any section 41 award without qualification", "any-43": "any section 43 award without qualification",
    "dynamic": "contract awarded by reference to a dynamic market",
    "tender": "open competitive award", "sign": "immediate permission to sign a contract",
}


def refs():
    return {"ja-rules": _reference("""
1 tender requires publish|一般競争|公告しなければならない
1 publish option gazette|官報
1 publish option newspaper|新聞紙
1 publish option posting|掲示
1 publish option other|その他の方法
1 normal minimum_notice ten|前日から起算して|少なくとも十日前
1 urgent permits shorten|急を要する|五日まで|できる
2 opening requires bidder|入札者を立ち会わせて|開札をしなければならない
2 absent requires staff|立ち会わないとき|入札事務に関係のない職員|なければならない
3 tie requires lot|二人以上|直ちに|くじを引かせて|なければならない
4 refusal permits substitute|前項|引かない者|関係のない職員|できる
"""), "en-rules": _reference("""
1 entry until mandatory|may not|end of the mandatory
2 entry later_until other|may not|if later|another standstill
3 urgent-41 exempt_from rule1|does not apply|section 41|paragraph 13 of Schedule 5
4 life-41 exempt_from rule1|does not apply|section 41|regulations under section 42
5 private-41 exempt_from rule1|does not apply|section 41|private utility
5 private-43 exempt_from rule1|does not apply|or 43|private utility
6 framework exempt_from rule1|does not apply|framework
7 dynamic exempt_from rule1|does not apply|dynamic market
8 light exempt_from rule1|does not apply|light touch
9 excepted voluntary_until voluntary|subsection (3)|may not|voluntary standstill period|provided for
10 voluntary minimum 8wd|may not be less|eight working days
10 voluntary starts publication|beginning with|published
""")}


def specs(root):
    snapshot = root/"inputs/snapshot"
    src.load_snapshot(snapshot)

    def build(name, selectors, terms, rules):
        source = read_source((snapshot/name).read_bytes(), name, xml_selectors=selectors)
        doc = requirement_document(source, layer="primary", origin=_origin(name))
        if [u["locator"]["xml_selector"] for u in doc["units"]] != selectors:
            raise ValueError("Unexpected order of numbered source provisions")
        return {"documents": [doc], "mode": "passage", "terms": terms, "relations": rules}

    rules = {"requires": RELATIONS["requires"], "option": "O is a stated alternative method for S.",
             "permits": "Under condition S the action O is permitted at discretion.",
             "minimum_notice": "In the case S the minimum notice requirement is O."}
    uk = {k: WAIT[k] for k in ("exempt_from", "until", "later_until", "voluntary_until", "minimum", "starts")}
    uk.update(option=RELATIONS["option"], grants="Condition S alone expressly grants permission O.")
    return {"ja-rules": build("jp-rules.xml", ["article-74-1", "article-81-1", "article-83-1", "article-83-2"], JP, rules),
            "en-rules": build("uk-2025-51.xml", ["section-51-" + k for k in
                              ("1-a", "1-b", "3-a", "3-b", "3-c", "3-d", "3-e", "3-f", "4", "5")], EN, uk)}


def followup(root):
    """Keep earlier documents untouched. Include an unused prepayment and inspection example."""
    source, rubric = specs(root), refs()
    source["ja-rules"]["scope"] = {"conditional": ["permits"], "unconditional": ["option"]}
    source["en-rules"]["scope"] = {"conditional": ["later_until", "voluntary_until"], "unconditional": ["option"]}
    name = "jp-rules.xml"
    selectors = ["article-101_2-1", "article-101_3-1", "article-101_4-1", "article-101_5-1"]
    reading = read_source((root/"inputs/snapshot"/name).read_bytes(), name, xml_selectors=selectors)
    doc = requirement_document(reading, layer="primary", origin=_origin(name))
    terms = {"ordinary": "法律又は政令に特別の規定がない通常の財産貸付料",
             "prepaid": "前納", "long": "貸付期間が六月以上", "short": "貸付期間が六月未満",
             "installments": "分割して定期に前納", "postpaid": "後納",
             "supervision": "監督の担当", "inspection": "検査の担当",
             "self": "契約担当官等が自ら行う", "assistant": "補助者に命じて行わせる",
             "delegate": "無関係の外部業者へ任せる",
             "covered": "特約により給付内容が担保されると認められ財務大臣の定める物件の買入れ",
             "any": "すべての買入契約", "omit-quantity": "数量の検査を省略",
             "omit-other": "数量以外のものの検査を省略"}
    source["ja-new"] = {"documents": [doc], "terms": terms, "mode": "passage",
                        "relations": {k: source["ja-rules"]["relations"][k] for k in ("requires", "option", "permits")},
                        "scope": source["ja-rules"]["scope"]}
    rubric["ja-new"] = _reference("""
1 ordinary requires prepaid|特別の規定がある場合を除く|前納させなければならない
1 long permits installments|六月以上|分割して定期に前納|できる
2 supervision option self|監督|契約担当官等|自ら
2 supervision option assistant|監督|補助者に命じて
3 inspection option self|検査|契約担当官等|自ら
3 inspection option assistant|検査|補助者に命じて
4 covered permits omit-other|特約|財務大臣|数量以外|省略することができる
""")
    return source, rubric


def freeze(root, *, scoped=False):
    inputs, rubric = specs(root), refs()
    controls = {"ja-rules": [["urgent", "requires", "shorten"], ["refusal", "requires", "substitute"],
                             ["absent", "permits", "staff"], ["publish", "option", "email"],
                             ["absent", "requires", "insider"]],
                "en-rules": [["any-41", "exempt_from", "rule1"], ["any-43", "exempt_from", "rule1"],
                             ["framework", "grants", "sign"], ["entry", "option", "other"],
                             ["voluntary", "starts", "following"]]}
    if scoped:
        inputs, rubric = followup(root)
        controls["ja-rules"] += [["lot", "option", "substitute"], ["tender", "minimum_notice", "ten"]]
        controls["ja-new"] = [["short", "permits", "installments"], ["long", "permits", "postpaid"],
                              ["prepaid", "option", "installments"], ["covered", "permits", "omit-quantity"],
                              ["any", "permits", "omit-other"], ["inspection", "option", "delegate"]]
    items = {"rubric.json": canonical_json(rubric), "controls.json": canonical_json(controls)}
    for tag, spec in inputs.items():
        req = requirement_request(spec)
        table = json.loads(req["wire"]["input"][1]["content"])["units"]
        checked_rubric({"spec": spec}, {"units": table}, rubric[tag])
        items[tag+".spec.json"] = canonical_json(spec)
        items[tag+".request.json"] = canonical_json(req["wire"])
    mode = "scoped" if scoped else "choices"
    items["plan.json"] = canonical_json(dict(mode=mode, order=list(inputs), model=MODEL, automatic_retries=0,
                                               snapshot=src.SNAPSHOT, sha256={k: sha256(v) for k, v in items.items()}))
    return items


def assess(root, destination, *, scoped=False):
    inputs = freeze(root, scoped=scoped)
    source = root / "live" / ("scoped" if scoped else "choices")
    if any((source/k).read_bytes() != v for k, v in inputs.items()):
        raise ValueError("Challenge did not use the pinned requests and references")
    runs, controls = {}, {}
    for key, banned in json.loads(inputs["controls.json"]).items():
        spec = json.loads(inputs[key+".spec.json"])
        req = requirement_request(spec)
        receipt = json.loads((source/(key+".receipt.json")).read_bytes())
        body = (source/(key+".answer.json")).read_bytes()
        if (receipt["model"] != MODEL or receipt["returned_model"] != MODEL or receipt["status"] != "complete"
                or receipt["http"] != 200 or receipt["outcome"] != "completed" or receipt["tag"] != key
                or receipt["wire_sha256"] != req["wire_sha256"] or receipt["request_id"] != req["request_id"]
                or receipt["answer_sha256"] != sha256(body)):
            raise ValueError("Review the recorded result before interpreting any proposal")
        answer = json.loads(body)
        runs[key] = dict(spec=spec, answer=answer, request_id=req["request_id"], provenance=receipt)
        proposed = [[r.get(f) for f in ("s", "p", "o")] for r in answer["claims"] if type(r) is dict]
        controls[key] = {" ".join(c): c not in proposed for c in banned}
    db = destination/"requirements.sqlite"
    pin = write_requirement_archive(db, runs)
    archive = read_requirement_archive(db, expected_id=pin)
    rubric = json.loads(inputs["rubric.json"])
    scores = {k: compare(v, rubric[k]) for k, v in archive["checked"].items()}
    return dict(archive_id=pin, scores=scores, absent=controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scoped", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.prepare:
        files = freeze(args.root, scoped=args.scoped)
        args.prepare.mkdir(exist_ok=False)
        for name, value in files.items():
            (args.prepare/name).write_bytes(value)
        print(sha256(files["plan.json"]), "0 requests sent")
    else:
        args.score.mkdir(exist_ok=False)
        report = assess(args.root, args.score, scoped=args.scoped)
        (args.score/"score.json").write_bytes(canonical_json(report))
        print(report["archive_id"], {k: v["strict"] for k, v in report["scores"].items()})
