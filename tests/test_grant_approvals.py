"""A grant approval is about one exact grant, not the underlying application."""
import pytest

from sr_adapter.approval_authority import compile_authority


def direct(key, obj, holder, approval=""):
    label = f"付与 {key} {obj} review 承認,委任 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z"
    return ("Board", holder, label + (" 要承認 継続 全て " + approval if approval else ""))


def compile_grants(*rows, opt_in=True):
    edges = [dict(source_id=source, target_id=target, label=label, claim_id=f"ref-{i}", anchor={"line": i})
             for i, (source, target, label) in enumerate(rows)]
    config = {"issuer_id": "Board"}
    if opt_in:
        config["grant_approvals"] = True
    return compile_authority(config, dict(edges=edges, issues=[], active_snapshot_id="0" * 64))["grants"]


def test_approval_language_is_source_bound_and_opt_in():
    grant = direct("a", "X", "A", "R:review:明示,L:review:有効")
    first = direct("r", "grant-a", "R")
    second = direct("l", "grant-a", "L")
    result = compile_grants(grant, second, first)
    assert result["a"]["source"]["line"] == 0
    assert result["a"]["approval_requirement"] == {
        "dependency": "continuous", "operator": "all",
        "terms": [{"scope": {"principal_id": who, "object_id": "grant-a", "operation_id": "review"},
                   "level": level} for who, level in (("R", "explicit"), ("L", "effective"))],
    }
    with pytest.raises(ValueError):
        compile_grants(grant, second, first, opt_in=False)
    # Earlier profiles do not reserve object IDs or infer approval rules.
    assert set(compile_grants(first, opt_in=False)) == {"r"}
    for rows in ((grant, first), (grant, first, direct("l", "grant-b", "L")),
                 (grant, first, direct("l", "grant-a", "M")), (first,)):
        with pytest.raises(ValueError, match="exact grant-"):
            compile_grants(*rows)


@pytest.mark.parametrize("suffix", [
    "予定 継続 全て R:review:明示", "要承認 全て R:review:明示", "要承認 継続 全て",
    "要承認 不明 全て R:review:明示", "要承認 継続 過半数 R:review:明示", "要承認 継続 全て R:review:明示 案",
    "要承認 継続 全て R:review:明示,R:review:有効", "要承認 継続 全て R:review:明示,",
    "要承認 継続 全て R:review:可", "要承認 継続 全て R:review", "要承認 継続 全て *:review:明示",
    "要承認 継続 全て R::有効", "要承認 継続 全て " + ",".join(f"R{i}:review:明示" for i in range(9)),
])
def test_requirements_do_not_silently_downgrade(suffix):
    source, target, label = direct("a", "X", "A")
    with pytest.raises(ValueError):
        compile_grants((source, target, label + " " + suffix), direct("r", "grant-a", "R"))


def test_cycles_including_unused_alternatives_and_subdelegations_fail_closed():
    with pytest.raises(ValueError, match="Cyclic"):
        compile_grants(direct("a", "grant-a", "A", "A:review:明示"))
    one = direct("a", "grant-b", "A", "B:review:明示,C:review:明示")
    with pytest.raises(ValueError, match="Cyclic"):
        compile_grants((one[0], one[1], one[2].replace("全て", "いずれか")),
                       direct("b", "grant-a", "B", "A:review:明示"), direct("c", "grant-a", "C"))
    delegated = ("A", "D", "委任 d a grant-b review 承認 2026-01-02T00:00:00Z 2026-03-01T00:00:00Z"
                 " 要承認 継続 全て B:review:明示")
    with pytest.raises(ValueError, match="Cyclic"):
        compile_grants(direct("a", "grant-b", "A"), delegated,
                       direct("b", "grant-d", "B", "A:review:明示"))


def test_depth_bound_is_independent_of_ledger_order():
    def layers(n):
        return [direct(str(i), "X" if i == 0 else f"grant-{i - 1}", f"P{i}",
                       f"P{i + 1}:review:明示" if i < n else "") for i in range(n + 1)]

    assert len(compile_grants(*reversed(layers(8)))) == 9
    with pytest.raises(ValueError, match="eight levels"):
        compile_grants(*layers(9))
