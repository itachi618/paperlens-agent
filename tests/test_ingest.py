from paperlens.ingest import canonical_section, ingest_text, parse_sections

SAMPLE = """# A Test Paper

## Abstract
We propose a method for testing chunkers thoroughly and carefully.

## 3. Method
The method splits text by section headings and packs paragraphs.

## Limitations
It only handles headings it recognizes, which is a real constraint.

## 结论
中文标题也应该被识别为结论部分，并保留元数据。
"""


def test_parse_sections_detects_title_and_sections():
    title, sections = parse_sections(SAMPLE)
    assert title == "A Test Paper"
    assert [name for name, _ in sections] == [
        "abstract", "method", "limitations", "conclusion",
    ]


def test_canonical_section_aliases():
    assert canonical_section("3.2 Experiments") == "experiments"
    assert canonical_section("摘要") == "abstract"
    assert canonical_section("Related Work") == "related_work"
    assert canonical_section("Acknowledgements") is None


def test_ingest_text_preserves_metadata_and_unique_ids():
    chunks = ingest_text(SAMPLE, doc_id="test-paper", source="test.md")
    assert chunks
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.doc_id == "test-paper" and c.title == "A Test Paper" for c in chunks)
    assert {c.section for c in chunks} >= {"abstract", "method", "limitations"}


def test_long_paragraph_is_split_under_max_chars():
    body = "# T\n\n## Method\n" + " ".join(
        f"Sentence number {i} explains an important detail." for i in range(80)
    )
    chunks = ingest_text(body, doc_id="long", max_chars=300)
    assert len(chunks) > 3
    assert all(len(c.text) <= 340 for c in chunks)


def test_arxiv_id_survives_as_doc_id(tmp_path):
    from paperlens.ingest import ingest_file

    path = tmp_path / "2304.02643.txt"
    path.write_text("# Segment Anything\n\nAbstract\n\nPromptable segmentation.\n",
                    encoding="utf-8")
    chunks = ingest_file(path)
    assert chunks and all(c.doc_id == "2304.02643" for c in chunks)
    assert chunks[0].title == "Segment Anything"
