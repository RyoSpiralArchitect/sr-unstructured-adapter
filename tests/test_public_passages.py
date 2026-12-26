"""Locators must retain the controlling text without silently importing adjacent provisions."""
import json

import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.legislation import extract_legislation
from sr_adapter.tables import canonical_json
from sr_adapter.working_days import uk_bank_holidays, working_day_window


JP = """<law_data_response>
<revision_info><law_title>合成規程</law_title><law_revision_id>sim-01</law_revision_id></revision_info>
<law_full_text><Law><LawBody>
<MainProvision><Chapter><Article Num="2_3"><ArticleTitle>第二条の三</ArticleTitle>
<Paragraph Num="1">
<ParagraphSentence><Sentence>届出を要す。</Sentence><Sentence Function="proviso">ただし次を除く。</Sentence></ParagraphSentence>
<Item Num="1"><ItemSentence><Sentence>甲</Sentence></ItemSentence></Item>
<Item Num="2"><ItemSentence><Sentence>乙</Sentence></ItemSentence></Item>
</Paragraph></Article></Chapter></MainProvision>
<SupplProvision><Article Num="2_3"><ArticleTitle>旧条文</ArticleTitle></Article></SupplProvision>
</LawBody></Law></law_full_text></law_data_response>""".encode()

UK = b"""<Legislation xmlns="http://www.legislation.gov.uk/namespaces/legislation"
 xmlns:dc="http://purl.org/dc/elements/1.1/" RestrictStartDate="2025-03-20">
<dc:title>Example only</dc:title><dc:language>en</dc:language><Primary><Body>
<P2 id="section-6-2"><P2para><Text>Does <Emphasis>not</Emphasis> apply to</Text>
<P3 id="section-6-2-a"><P3para><Text>air</Text></P3para></P3>
<P3 id="section-6-2-b"><P3para><Text>rail</Text></P3para></P3>
</P2para></P2>
<ListItem><Para><Text><Term id="term-amount">amount</Term> means</Text>
<OrderedList><ListItem><Para><Text>an integer</Text></Para></ListItem></OrderedList></Para></ListItem>
</Body></Primary></Legislation>"""


def test_jp_proviso_item_is_scoped_and_duplicate_locators_are_not_guessed():
    keys = ["article-2_3-1-2", "article-2_3-1"]
    result = extract_legislation(JP, selectors=keys)
    assert result == extract_legislation(JP, selectors=keys[::-1])
    assert result["source_sha256"] == sha256(JP) and result["language"] == "ja"
    item = result["passages"][keys[0]]
    assert item["context"] == ["届出を要す。", "ただし次を除く。"] and item["lines"] == ["乙"]
    assert result["passages"][keys[1]]["has_children"] and not item["has_children"]
    assert "甲" not in str(result) and "旧条文" not in str(result)
    assert result["selection_id"] == sha256(canonical_json({k: v for k, v in result.items() if k != "selection_id"}))
    for changed in (JP.replace(b'Num="1"><ItemSentence>', b'Num="2"><ItemSentence>'),
                    JP.replace(b'Item Num="2"', b'Item Hide="true" Num="2"')):
        with pytest.raises(ValueError):
            extract_legislation(changed, selectors=keys)
    for bad in [keys*2, ["article-2_3-1-9"], ["article-2"], ["../"], []]:
        with pytest.raises(ValueError):
            extract_legislation(JP, selectors=bad)


def test_uk_exception_keeps_negation_and_definition_list():
    keys = ["section-6-2", "section-6-2-b", "term-amount"]
    result = extract_legislation(UK, selectors=keys)
    assert result["language"] == "en"
    assert result["passages"][keys[0]]["has_children"]
    entry = result["passages"][keys[1]]
    assert entry["context"] == ["Does not apply to"] and entry["lines"] == ["rail"]
    assert result["passages"]["term-amount"]["lines"] == ["amount means", "an integer"]
    assert "air" not in str(result["passages"])
    for bad in (UK.replace(b"section-6-2-a", b"section-6-2-b"), b"<!DOCTYPE bad>" + UK, b"<html/>",
                b"\0"+UK, UK[:-6], UK.replace(b"term-amount", b"other")):
        with pytest.raises(ValueError):
            extract_legislation(bad, selectors=keys)


def _calendar():
    return {region: {"division": region,
                     "events": [{"date": "2026-12-25"}, {"date": "2026-12-28"}, {"date": "2027-01-01"}]}
            for region in ("england-and-wales", "scotland", "northern-ireland")}


def test_working_days_include_eligible_first_day_and_exclude_regional_holiday():
    data = _calendar()
    data["scotland"]["events"].append({"date": "2027-01-04"})
    source = canonical_json(data)
    calendar = uk_bank_holidays(source)
    window = working_day_window("2026-12-18", 8, **calendar)
    assert window["source_sha256"] == sha256(source)
    assert window["working_days"][0] == "2026-12-18" and window["last_working_day"] == "2026-12-31"
    assert window["next_working_day"] == "2027-01-05"
    assert window["skipped"][-1] == dict(date="2027-01-04", weekend=False, regions=["scotland"])
    assert working_day_window("2027-01-02", 1, **calendar)["next_working_day"] == "2027-01-06"
    with pytest.raises(ValueError):
        working_day_window("2027-12-31", 1, **calendar)
    with pytest.raises(ValueError):
        uk_bank_holidays(json.dumps({"scotland": data["scotland"]}).encode())
    del calendar["holidays"]["scotland"]
    england = working_day_window("2026-12-18", 8, **calendar)
    assert england["next_working_day"] == "2027-01-04" and england["calendar_id"] != window["calendar_id"]


def test_invalid_calendars_and_counts_cannot_imply_working_days():
    data = _calendar()
    data["scotland"]["events"].append({"date": "2027-01-01"})
    with pytest.raises(ValueError, match="Duplicate"):
        uk_bank_holidays(canonical_json(data))
    with pytest.raises(ValueError, match="Duplicate"):
        uk_bank_holidays(b'{"scotland": {}, "scotland": {}}')
    data = _calendar()
    data["scotland"]["division"] = "other"
    with pytest.raises(ValueError):
        uk_bank_holidays(canonical_json(data))
    calendar = uk_bank_holidays(canonical_json(_calendar()))
    for start, n in [("2026-01-01", 0), ("2026-01-01", True), ("2026-04-31", 5), ("2024-01-01", 3)]:
        with pytest.raises(ValueError):
            working_day_window(start, n, **calendar)


def test_unmodelled_sibling_or_nested_scopes_are_not_flattened():
    interleaved = UK.replace(b"</P2para>", b"<Text>except</Text></P2para>")
    with pytest.raises(ValueError, match="interleaved"):
        extract_legislation(interleaved, selectors=["section-6-2-a"])
    with pytest.raises(ValueError, match="defined term"):
        extract_legislation(UK.replace(b" means", b" or <Term>sum</Term> means"), selectors=["term-amount"])
    columns = JP.replace(b"</ItemSentence>", b"<Column><Sentence>extra</Sentence></Column></ItemSentence>")
    with pytest.raises(ValueError, match="sentence"):
        extract_legislation(columns, selectors=["article-2_3-1-2"])


@pytest.mark.parametrize(("tag", "attr"), [(b"MainProvision", b'Hide="1"'), (b"Chapter", b'Hide="true"'),
                                         (b"Chapter", b'Delete=" true "'), (b"Article", b'Hide="yes"'),
                                         (b'Item Num="2"', b'Delete="1"'), (b"Sentence", b'Hide="1"')])
def test_jp_rejects_unavailable_ancestors_and_selected_text(tag, attr):
    changed = JP.replace(b"<" + tag, b"<" + tag + b" " + attr, 1)
    with pytest.raises(ValueError, match="Unavailable"):
        extract_legislation(changed, selectors=["article-2_3-1-2"])


def test_jp_hidden_sibling_does_not_hide_a_visible_item():
    changed = JP.replace(b'<Chapter>', b'<Chapter Hide="false" Delete="0">').replace(
        b'<Item Num="1">', b'<Item Num="1" Hide="1">')
    key = "article-2_3-1-2"
    assert extract_legislation(changed, selectors=[key])["passages"][key]["lines"] == ["乙"]
