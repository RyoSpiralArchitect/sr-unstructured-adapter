"""Authority labels are an opt-in, bounded language, independent of diagram order."""
import pytest

from sr_adapter.approval_authority import compile_authority

ROOT = "Board 付与 one X loan 承認,委任 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z A"
FIRST = "A 委任 two one X loan 承認,委任 2026-01-02T00:00:00Z 2026-03-01T00:00:00Z B"
SECOND = "B 委任 three two X loan 承認 2026-01-03T00:00:00Z 2026-02-01T00:00:00Z C"
WITHDRAWAL = "A 撤回 two 2026-01-04T00:00:00Z B"


def _compile(*lines):
    edges = []
    for i, line in enumerate(lines):
        issuer, text = line.split(" ", 1)
        label, recipient = text.rsplit(" ", 1)
        edges.append(dict(source_id=issuer, target_id=recipient, label=label, claim_id=f"ref-{i}", anchor={"line": i}))
    return compile_authority({"issuer_id": "Board"}, dict(edges=edges, issues=[], active_snapshot_id="0" * 64))


def test_out_of_order_ledger_and_timezone_offsets():
    result = _compile(WITHDRAWAL, SECOND, FIRST, ROOT.replace("00:00:00Z", "09:00:00+09:00"))
    grant = result["grants"]["three"]
    assert grant["chain"] == ["one", "two", "three"]
    assert grant["principal_id"] == "A" and grant["actor_id"] == "C"
    assert result["grants"]["two"]["withdrawal"]["source"]["line"] == 0
    assert result["grants"]["one"]["starts_at"] == "2026-01-01T00:00:00Z"


@pytest.mark.parametrize("lines", [
    (), (ROOT, ROOT), (FIRST,), (ROOT, SECOND), (WITHDRAWAL,),
    (ROOT, ROOT.replace(" A", " B")),
    (ROOT, FIRST.replace("one", "two")),
    (ROOT, FIRST.replace("one", "three"), SECOND),
    (ROOT, FIRST, SECOND[:-1] + "A"),
    (ROOT, FIRST, SECOND[:-1] + "Board"),
    (ROOT, FIRST.replace("A 委任", "C 委任")),
    (ROOT, FIRST.replace("委任 two", "付与 two")),
    (ROOT, FIRST.replace("承認,委任", "取消")),
    (ROOT.replace("承認,委任", "承認"), FIRST),
    (ROOT, FIRST.replace("loan", "risk")),
    (ROOT, FIRST.replace(" X ", " Y ")),
    (ROOT, FIRST.replace("01-02", "01-01").replace("00:00:00Z", "00:00:00+09:00")),
    (ROOT, FIRST.replace("03-01", "04-02")),
    (ROOT, FIRST, WITHDRAWAL, WITHDRAWAL),
    (ROOT, FIRST, WITHDRAWAL.replace("A 撤回", "C 撤回")),
    (ROOT, FIRST, WITHDRAWAL[:-1] + "C"),
    (ROOT, FIRST, WITHDRAWAL.replace("01-04", "03-01")),
    (ROOT, FIRST, WITHDRAWAL.replace("01-04", "01-01")),
    (ROOT, FIRST, SECOND, WITHDRAWAL.replace("01-04", "01-03")),
    (ROOT, FIRST, SECOND, "Board 撤回 one 2026-01-03T00:00:00Z A"),
    (ROOT.replace("付与", "付与予定"),), (ROOT.replace("X", "*"),),
    (ROOT.replace("承認,委任", "承認,承認"),), (ROOT.replace("承認", "全権"),),
    (ROOT.replace("04-01", "01-01"),), (ROOT.replace("Z", ""),),
    (ROOT + " 案",),
])
def test_malformed_or_widened_authority_is_rejected(lines):
    with pytest.raises(ValueError):
        _compile(*lines)


def test_no_implicit_depth_extension():
    lines = [ROOT]
    parent = "one"
    actor = "A"
    for i in range(2, 10):
        child = f"p{i}"
        lines.append(f"{actor} 委任 {i} {parent} X loan 承認,委任 2026-01-02T00:00:00Z 2026-03-01T00:00:00Z {child}")
        parent, actor = str(i), child
    assert len(_compile(*lines[:-1])["grants"]["8"]["chain"]) == 8
    with pytest.raises(ValueError, match="eight grants"):
        _compile(*lines)
