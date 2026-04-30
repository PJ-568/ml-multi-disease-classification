"""Tests for data loading, analysis, and symptom categorization."""


def test_symptom_categories_coverage():
    """Every symptom should be assigned to a category with non-empty symptom list."""
    from src.pipeline.data import get_symptoms_by_category, get_all_symptoms

    categories = get_symptoms_by_category()
    all_categorized: set[str] = set()
    for cat in categories:
        assert cat["name"], f"Category with empty name: {cat}"
        assert isinstance(cat["symptoms"], list)
        assert len(cat["symptoms"]) > 0, f"Empty category: {cat['name']}"
        for s in cat["symptoms"]:
            all_categorized.add(s)

    all_symptoms = set(get_all_symptoms())
    uncategorized = all_symptoms - all_categorized
    assert len(uncategorized) == 0, f"Uncategorized symptoms: {sorted(uncategorized)}"


def test_symptom_categories_no_duplicates():
    """A symptom should not appear in more than one category."""
    from src.pipeline.data import get_symptoms_by_category

    categories = get_symptoms_by_category()
    seen: set[str] = set()
    for cat in categories:
        for s in cat["symptoms"]:
            assert s not in seen, f"Duplicate symptom '{s}' in category '{cat['name']}'"
            seen.add(s)


def test_symptom_categories_known_assignments():
    """Known symptoms should be in expected categories."""
    from src.pipeline.data import get_symptoms_by_category

    categories = {c["name"]: set(c["symptoms"]) for c in get_symptoms_by_category()}
    assert "headache" in categories["头部"], "headache should be in 头部"
    assert "bleeding from ear" in categories["耳部"], "bleeding from ear should be in 耳部"
    assert "chest tightness" in categories["胸部"], "chest tightness should be in 胸部"
    assert "abdominal pain" not in categories["胸部"], "abdominal pain should NOT be in 胸部"
