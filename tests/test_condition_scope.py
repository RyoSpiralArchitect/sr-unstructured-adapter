import pytest

from sr_adapter.condition_scope import EXCLUSIVE_QUALIFIER, EXPLICIT_XOR, verify_explicit_scope


def spans(text, *facts):
    return {fact: (text.index(fact), text.index(fact) + len(fact)) for fact in facts}


@pytest.mark.parametrize(
    ("text", "inner_text", "inner", "outer"),
    [
        ("（甲または乙）かつ丙", "（甲または乙）", ("or", ["甲", "乙"]), ("and", ["inner", "丙"])),
        ("甲または（乙かつ丙）", "（乙かつ丙）", ("and", ["乙", "丙"]), ("or", ["甲", "inner"])),
        ("（甲または乙）が成立しない", "（甲または乙）", ("or", ["甲", "乙"]), ("not", ["inner"])),
        ("（甲が成立しない）または乙", "（甲が成立しない）", ("not", ["甲"]), ("or", ["inner", "乙"])),
        ("NOT (甲 OR 乙)", "(甲 OR 乙)", ("or", ["甲", "乙"]), ("not", ["inner"])),
        ("NOT (甲) OR 乙", "NOT (甲)", ("not", ["甲"]), ("or", ["inner", "乙"])),
        ("（甲）が成立しないまたは乙", "（甲）が成立しない", ("not", ["甲"]), ("or", ["inner", "乙"])),
        ("¬(甲 OR 乙)", "(甲 OR 乙)", ("or", ["甲", "乙"]), ("not", ["inner"])),
        ("甲 AND (乙 AND 丙)", "(乙 AND 丙)", ("and", ["乙", "丙"]), ("and", ["甲", "inner"])),
    ],
)
def test_scope_returns_original_node_intervals(text, inner_text, inner, outer):
    facts = spans(text, *(fact for fact in "甲乙丙" if fact in text))
    verified = verify_explicit_scope(text, facts, {"inner": inner, "root": outer}, "root")
    assert verified == {**facts, "inner": (text.index(inner_text), text.index(inner_text) + len(inner_text)),
                        "root": (0, len(text))}


def test_unparenthesized_single_connective_allows_n_ary_operands():
    text = "甲\nまたは　乙 または 丙"
    facts = spans(text, "甲", "乙", "丙")
    assert verify_explicit_scope(text, facts, {"or": ("or", ["甲", "乙", "丙"])}, "or") == {
        **facts, "or": (0, len(text)),
    }


@pytest.mark.parametrize("text", ["甲または乙かつ丙", "（甲または乙かつ丙）"])
def test_mixed_connectives_at_the_same_level_are_ambiguous(text):
    formula = {"inner": ("and", ["乙", "丙"]), "root": ("or", ["甲", "inner"])}
    with pytest.raises(ValueError, match="Mixed AND and OR"):
        verify_explicit_scope(text, spans(text, "甲", "乙", "丙"), formula, "root")


@pytest.mark.parametrize("text", ["甲または乙が成立しない", "甲 OR NOT 乙"])
def test_ungrouped_negation_next_to_a_connective_is_ambiguous(text):
    formula = {"inner": ("not", ["乙"]), "root": ("or", ["甲", "inner"])}
    with pytest.raises(ValueError, match="Negation alongside"):
        verify_explicit_scope(text, spans(text, "甲", "乙"), formula, "root")


@pytest.mark.parametrize(
    ("text", "facts"),
    [
        ("甲または乙", ("甲または乙",)),
        ("甲が成立しない", ("甲が成立しない",)),
        ("許可なし", ("許可なし",)),
        ("甲、乙", ("甲、乙",)),
        ("¬甲", ("¬甲",)),
        ("甲∧乙", ("甲∧乙",)),
        ("甲または乙", ("甲",)),
        ("甲及び(乙）", ("甲", "乙")),
    ],
)
def test_opaque_or_missing_text_and_malformed_delimiters_are_rejected(text, facts):
    with pytest.raises(ValueError):
        verify_explicit_scope(text, spans(text, *facts), {}, facts[0])


@pytest.mark.parametrize(
    "formulas",
    [
        {"inner": ("and", ["乙", "丙"]), "root": ("or", ["甲", "inner"])},
        {"inner": ("or", ["乙", "甲"]), "root": ("and", ["inner", "丙"])},
        {"inner": ("or", ["甲", "甲"]), "root": ("and", ["inner", "丙"])},
        {"inner": ("or", ["甲", "乙"]), "root": ("and", ["inner", "丙"]), "unused": ("not", ["甲"])},
    ],
)
def test_formula_must_match_order_scope_and_reachability(formulas):
    text = "（甲または乙）かつ丙"
    with pytest.raises(ValueError):
        verify_explicit_scope(text, spans(text, "甲", "乙", "丙"), formulas, "root")


@pytest.mark.parametrize("text", ["甲 XOR 乙", "甲⊕乙", "（甲または乙）のいずれか一方だけが成立する",
                                  "（甲または乙）の一方のみ", "（甲または乙）のどちらか一方だけ"])
def test_boundary_verifies_exact_exclusive_disjunction_scope(text):
    facts = spans(text, "甲", "乙")
    formula = {"root": ("xor", ["甲", "乙"])}
    assert verify_explicit_scope(text, facts, formula, "root", boundary_logic=True) == {**facts, "root": (0, len(text))}
    with pytest.raises(ValueError, match="explicit exclusivity"):
        verify_explicit_scope(text, facts, {"root": ("or", ["甲", "乙"])}, "root", boundary_logic=True)
    with pytest.raises(ValueError):
        verify_explicit_scope(text, facts, formula, "root")


@pytest.mark.parametrize("group", ["（甲⊕乙）", "（（甲または乙）の一方のみ）"])
def test_boundary_allows_negating_a_separately_delimited_xor(group):
    text = f"NOT {group}"
    facts = spans(text, "甲", "乙")
    formula = {"inner": ("xor", ["甲", "乙"]), "root": ("not", ["inner"])}
    assert verify_explicit_scope(text, facts, formula, "root", boundary_logic=True) == {
        **facts, "inner": (4, len(text)), "root": (0, len(text)),
    }


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("甲または乙の一方のみ", "parenthesized binary OR"),
        ("（甲かつ乙）の一方のみ", "parenthesized binary OR"),
        ("（甲または乙または丙）の一方のみ", "parenthesized binary OR"),
        ("甲⊕乙⊕丙", "exactly two operands"),
        ("甲⊕乙かつ丙", "mixed with another connective"),
        ("NOT （甲または乙）の一方のみ", "requires separate parentheses"),
        ("（甲または乙）の一方のみが成立しない", "requires separate parentheses"),
    ],
)
def test_boundary_rejects_undelimited_or_overspecified_exclusivity(text, reason):
    facts = spans(text, *(fact for fact in "甲乙丙" if fact in text))
    with pytest.raises(ValueError, match=reason):
        verify_explicit_scope(text, facts, {"root": ("xor", list(facts))}, "root", boundary_logic=True)


def test_boundary_exclusivity_cannot_disappear_into_a_fact_label():
    text = "片方だけ"
    with pytest.raises(ValueError, match="cannot absorb"):
        verify_explicit_scope(text, spans(text, text), {}, text, boundary_logic=True)
    assert EXPLICIT_XOR.search("甲⊕乙")[0] == "⊕"
    assert EXCLUSIVE_QUALIFIER.search("甲または乙の一方のみ")[0] == "の一方のみ"
    assert EXCLUSIVE_QUALIFIER.search("両方不可")[0] == "両方不可"
