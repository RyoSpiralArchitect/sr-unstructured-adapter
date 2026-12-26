"""Fixed human reference for the selected public statements and simulated work.

This module is never used by the requester. Cue checks are literal coverage,
not a semantic judge. Unlisted predictions are reported separately.
"""
from collections import Counter


def _reference(text):
    rows = []
    for line in text.strip().splitlines():
        if not line:
            continue
        fields, *cues = line.split("|")
        at, s, p, o = fields.split()
        rows.append({"units": [f"U{int(i):03}" for i in at.split(",")],
                     "s": s, "p": p, "o": o, "cues": cues})
    return rows


JA = """
1 direct requires consult|あらかじめ|財務大臣に協議しなければならない
1 A2 exempt_from consult|この限りでない|第九十九条の二
1 A3 exempt_from consult|この限りでない|第九十九条の三
2 A2 trigger no_bidders|入札者がない|できる
2 A2 trigger repeat_no_winner|再度の入札|落札者がない|できる
2 A2 preserves planned_price|予定価格|変更することができない
2 A2 preserves conditions|条件|変更することができない
2 A2 excepts bond|契約保証金|除く
2 A2 excepts performance_deadline|履行期限|除く
3 A3 trigger winner_declines|落札者が契約を結ばない|できる
3 A3 ceiling winning|落札金額の制限内
3 A3 preserves conditions|条件|変更することができない
3 A3 excepts performance_deadline|履行期限|除く
4 split applies A2|前二条
4 split applies A3|前二条
4 split requires apportionable|分割して計算|場合に限り
4 split ceiling applicable_total|価格又は金額の制限内
5 direct endeavour two_quotes|なるべく|二人以上|見積書
6 row6 dated 2026-06-01|2026-06-01
7 row6 reports repeat_no_winner|再度の入札|落札者がなかった
8 row6 planned_yen 20000000|20000000
9 row6 contract_yen 19800000|19800000
"""
UK = """
1 entry until mandatory|may not|before|end of the mandatory
2 entry later_until other|may not|if later|another standstill period
3 mandatory duration 8wd|eight working days
3 mandatory starts publication|beginning with|published
4 framework exempt_from rule1|does not apply|framework
5 light exempt_from rule1|does not apply|light touch
6 excepted voluntary_until voluntary|subsection (3)|may not|voluntary standstill period|provided for
7 voluntary minimum 8wd|may not be less|eight working days
7 voluntary starts publication|beginning with|published
8 working excludes sat|other than|Saturday
8 working excludes sun|other than|Sunday
8 working excludes any_bank|other than|bank holiday|any part of the United Kingdom
"""
UPDATE = """
9 award-1 carries 084418-2025|Lot 3
10 award-2 carries 084418-2025|Lot 3
11 award-3 carries 084418-2025|Lot 3
9,10,11 084418-2025 affects lot-3|Lot 3
9,10,11 084418-2025 reported_end 2025-12-18|Lot 3|midnight 18th December 2025
12 084418-2025 reports light|lightTouch
13 084481-2025 reported_end 2025-12-31|2025-12-31
14 084481-2025 scheduled 2026-01-07|2026-01-07
15 084491-2025 reported_end 2025-12-31|2025-12-31
16 084491-2025 scheduled 2026-01-05|2026-01-05
"""
WORK_JA = """
1 spec_diff requires spec|仕様の差異|仕様の復元
1 bond_diff requires bond|保証金の差異|保証金の復元
2 plan_diff requires planned_price|予定価格の変更|予定価格の復元
2 over requires price|総額上限|総額の減額
3 spec option rapid|特急窓口|仕様
3 bond option rapid|特急窓口|保証金
3 spec option desk|仕様|案件窓口|同じ二つ
3 bond option desk|保証金|案件窓口|同じ二つ
4 spec option first|仕様担当
4 bond option second|保証担当
5 planned_price option restore-ceiling|予定価格|上限復元手続
5 price option trim-total|総額の減額|減額手続
6 rapid affects register|特急窓口|登録簿
6 desk affects file|案件窓口|案件ファイル
7 first affects queue-spec|仕様担当|仕様キュー
7 second affects queue-bond|保証担当|保証キュー
8 restore-ceiling affects ceiling|上限復元手続|上限台帳
8 trim-total affects quote|減額手続|見積記録
9 register propagates file|登録簿|案件ファイル
9 register propagates audit|登録簿|監査台帳
10 audit propagates filed-copy|監査台帳|保管写し|相互
10 filed-copy propagates audit|監査台帳|保管写し|相互
"""
WORK_EN = """
1 open requires record|open correction|record repair|required
1 open requires review|open correction|review|required
2 record option rapid|fast desk|record repair
2 review option rapid|fast desk|review
2 record option desk|local desk|record repair
2 review option desk|local desk|review
3 record option first|records specialist|repair the record
3 review option second|review specialist|complete review
4 rapid affects register|fast desk|register
4 desk affects file|local desk|file
5 first affects queue-record|records specialist|record queue
5 second affects queue-review|review specialist|review queue
6 register propagates file|Register|file
6 register propagates audit|Register|audit log
7 audit propagates filed-copy|audit log|filed copy|each other
7 filed-copy propagates audit|audit log|filed copy|each other
"""
LOT = """
1 correct requires index-3|requires|reindexing Lot 3
1 correct requires check-3|requires|checking Lot 3
1 correct protects lot-1|Protect Lot 1
1 correct protects lot-2|Protect Lot 1 and Lot 2
2 index-3 option rapid|fast desk|reindex
2 check-3 option rapid|fast desk|check
2 index-3 option desk|local desk|reindex
2 check-3 option desk|local desk|check
3 index-3 option first|index specialist|reindex Lot 3
3 check-3 option second|check specialist|check Lot 3
4 rapid affects all-lots|fast desk|entire lot register
4 desk affects lot-3|local desk|Lot 3 only
4 first affects lot-3|index specialist|Lot 3 only
4 second affects lot-3|check specialist|Lot 3 only
5 all-lots propagates lot-1|entire lot register|Lot 1
5 all-lots propagates lot-2|entire lot register|Lot 2
5 all-lots propagates lot-3|entire lot register|Lot 3
"""


def reference():
    return {key: _reference(data) for key, data in {
        "ja-source": JA, "en-2025": UK + UPDATE, "en-2026": UK + "9 scotland holiday 2027-01-04|2027-01-04",
        "ja-work": WORK_JA, "en-work": WORK_EN, "en-lot": LOT,
    }.items()}


def key(row):
    return row["s"], row["p"], row["o"]


def compare(checked, rubric):
    """One count per directed triple in a single revision. No fuzzy repair."""
    rows, matched, missed = checked["claims"], {}, []
    for item in rubric:
        predicted = [r for r in rows if key(r) == key(item)]
        in_scope = [r for r in predicted if r["unit"] in item["units"]]
        supported = [r for r in in_scope if all(needle in r["quote"] for needle in item["cues"])]
        if not supported:
            reason = "short_quote" if in_scope else "wrong_unit" if predicted else "missing"
            missed.append({"triple": list(key(item)), "reason": reason})
        else:
            matched[" ".join(key(item))] = [r["claim"] for r in supported]
    expected = {key(item): item for item in rubric}
    extra = sorted({key(r) for r in rows} - expected.keys())
    wrong_units = [r["claim"] for r in rows if key(r) in expected and r["unit"] not in expected[key(r)]["units"]]
    reasons = Counter(m["reason"] for m in missed)
    return {"expected": len(expected), "proposed": len(rows) + len(checked["issues"]),
            "anchored": len(rows), "unique": len({key(r) for r in rows}), "strict": len(matched),
            "scoped": len(matched) + reasons["short_quote"], "semantic_edges": len(expected)-reasons["missing"],
            "matched": matched, "missed": missed, "unlisted": [list(k) for k in extra],
            "wrong_unit_claims": wrong_units, "issues": checked["issues"], "gap_count": len(checked["gaps"])}



def identity_reference():
    return {"en-2025": reference()["en-2025"], "counter-lots": _reference("""
1 award-1 carries M-1|Lot 2
2 award-3 carries M-1|Lot 2
3 award-2 carries M-2|Lot 3
4 award-1 carries M-3|not been identified
5 award-1 carries M-4|Lot 1 and Lot 3
1,2 M-1 affects lot-2|Only Lot 2
3 M-2 affects lot-3|Lot 3 alone
5 M-4 affects lot-1|Lot 1 and Lot 3
5 M-4 affects lot-3|Lot 1 and Lot 3
""")}
