import pytest

from paperlens.reading import build_card, compare_papers, list_documents


def test_list_documents(sample_chunks):
    docs = list_documents(sample_chunks)
    assert len(docs) == 4
    assert all(doc["chunks"] > 0 for doc in docs)


def test_build_card_extracts_aspects(sample_chunks):
    card = build_card("pet-lesion-segmentation", sample_chunks)
    assert "PET" in card.title
    assert card.method and card.limitations
    assert card.sources["method"]


def test_build_card_unknown_doc_raises(sample_chunks):
    with pytest.raises(ValueError):
        build_card("no-such-paper", sample_chunks)


def test_compare_table_has_aspects_and_citations(sample_chunks):
    table = compare_papers(
        ["interactive-3d-medical-segmentation", "pet-lesion-segmentation"],
        sample_chunks,
    )
    for aspect in ("contribution", "method", "experiments", "limitations"):
        assert f"| {aspect} |" in table
    assert "::" in table  # chunk citations present


def test_compare_needs_two_papers(sample_chunks):
    with pytest.raises(ValueError):
        compare_papers(["pet-lesion-segmentation"], sample_chunks)
