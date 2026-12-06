from ingestion.chunkers.pdf_chunker import (
    ChunkingStats,
    FilingInfo,
    chunk_filing,
    locate_spans,
    page_for_offset,
    split_sections,
)
from ingestion.loaders.pdf_loader import pages_to_document, table_to_markdown

FILING = FilingInfo(doc_name="ACME_2020_10K", company="Acme", doc_type="10k", year=2020)


def _doc(pages):
    return pages_to_document(pages=pages, source="acme.pdf", title="ACME_2020_10K")


def test_pages_to_document_offsets_point_at_each_page() -> None:
    document, offsets = _doc(["page zero", "page one", "page two"])
    for index, offset in enumerate(offsets):
        assert document.text[offset:].startswith(["page zero", "page one", "page two"][index])
    assert document.metadata["page_count"] == 3


def test_page_for_offset() -> None:
    offsets = [0, 11, 30]
    assert page_for_offset(offsets, 0) == 0
    assert page_for_offset(offsets, 10) == 0
    assert page_for_offset(offsets, 11) == 1
    assert page_for_offset(offsets, 500) == 2


def test_page_strategy_one_chunk_per_nonempty_page_with_zero_indexed_pages() -> None:
    document, offsets = _doc(["alpha text", "", "gamma text"])
    chunks = chunk_filing(document, offsets, FILING, strategy="page", prefix="none")
    assert [(c.text, c.metadata["page_start"], c.metadata["page_end"]) for c in chunks] == [
        ("alpha text", 0, 0),
        ("gamma text", 2, 2),
    ]


def test_recursive_chunks_carry_page_spans_that_cover_their_text() -> None:
    pages = [" ".join(f"p{page}w{word}" for word in range(60)) for page in range(4)]
    document, offsets = _doc(pages)
    stats = ChunkingStats()
    chunks = chunk_filing(document, offsets, FILING, strategy="recursive", chunk_size=200, chunk_overlap=20, prefix="none", stats=stats)
    assert stats.unlocated == 0
    for chunk in chunks:
        first = int(chunk.text.split()[0].split("w")[0][1:])
        last = int(chunk.text.split()[-1].split("w")[0][1:])
        assert chunk.metadata["page_start"] == first
        assert chunk.metadata["page_end"] == last
    assert any(c.metadata["page_start"] != c.metadata["page_end"] for c in chunks) or len(chunks) > 4


def test_chunk_metadata_has_filing_fields() -> None:
    document, offsets = _doc(["one page"])
    chunk = chunk_filing(document, offsets, FILING, strategy="page")[0]
    for key, value in {"company": "Acme", "doc_name": "ACME_2020_10K", "doc_type": "10k", "year": 2020}.items():
        assert chunk.metadata[key] == value


def test_prefix_modes() -> None:
    document, offsets = _doc(["first", "second"])
    title = chunk_filing(document, offsets, FILING, strategy="page", prefix="title")
    none = chunk_filing(document, offsets, FILING, strategy="page", prefix="none")
    filing = chunk_filing(document, offsets, FILING, strategy="page", prefix="filing")
    assert title[1].contextual_text == "ACME_2020_10K: second"
    assert none[1].contextual_text == "second"
    assert filing[1].contextual_text == "Acme · 10-K annual report · FY2020 · page 2: second"
    assert filing[1].text == "second"


def test_duplicate_chunks_are_dropped_and_counted() -> None:
    document, offsets = _doc(["Table of Contents", "body", "Table of Contents"])
    stats = ChunkingStats()
    chunks = chunk_filing(document, offsets, FILING, strategy="page", stats=stats)
    assert len(chunks) == 2 and stats.duplicates == 1
    assert len({c.chunk_id for c in chunks}) == 2


def test_locate_spans_handles_whitespace_the_splitter_dropped() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    spans = locate_spans(text, ["alpha beta", "gamma delta", "epsilon zeta"])
    assert [text[s:e] for s, e in spans] == ["alpha beta", "gamma delta", "epsilon zeta"]
    stats = ChunkingStats()
    page_break = "end of page one\n\nstart of page two and more words"
    chunk = "end of page one\nstart of page two and more words"  # one newline dropped
    assert locate_spans(page_break, [chunk], stats=stats) == [(0, len(page_break))]
    assert stats.unlocated == 0
    locate_spans(page_break, ["totally different"], stats=stats)
    assert stats.unlocated == 1


def test_split_sections_finds_items_and_merges_tiny_ones() -> None:
    body = "x " * 200
    text = (
        "Cover page\n"
        "Item 1. Business\nItem 7. MD&A\n"  # table-of-contents lines -> tiny, merged forward
        f"PART II\nItem 7. Management's Discussion and Analysis\n{body}\n"
        f"ITEM 8. FINANCIAL STATEMENTS\n{body}"
    )
    sections = split_sections(text, min_chars=100)
    headings = [heading for _, _, heading in sections]
    assert headings[-2].startswith("Item 7. Management")
    assert headings[-1] == "Item 8. FINANCIAL STATEMENTS"
    assert sections[0][0] == 0 and sections[-1][1] == len(text)


def test_section_strategy_puts_heading_in_contextual_text() -> None:
    body = "Revenue grew. " * 40
    document, offsets = _doc([f"Item 7. Management's Discussion and Analysis\n{body}"])
    chunks = chunk_filing(document, offsets, FILING, strategy="section", chunk_size=300, chunk_overlap=30, prefix="filing")
    assert chunks and all("Item 7. Management" in c.contextual_text for c in chunks)
    assert chunks[0].contextual_text.startswith("Acme · 10-K annual report · FY2020 · page 1 > Item 7.")


def test_table_to_markdown_drops_empty_rows_and_columns() -> None:
    rows = [["", "2018", None, "2017"], [None, None, None, None], ["Revenue", "1,000", "", "900"]]
    assert table_to_markdown(rows) == "|  | 2018 | 2017 |\n| --- | --- | --- |\n| Revenue | 1,000 | 900 |"
    assert table_to_markdown([[None, ""]]) == ""


def test_locate_spans_is_not_pulled_to_a_later_repeat_of_the_same_paragraph() -> None:
    paragraph = "Blizzard distributes products through related-party companies worldwide."
    filler = " ".join(f"word{i}" for i in range(400))
    # at its real position one newline was dropped by the splitter; verbatim later on
    text = f"intro text here\n\n{paragraph}\n{filler}\n{paragraph}"
    chunks = ["intro text here", f"{paragraph}"]
    text_with_break = text.replace(paragraph, paragraph.replace(" related-party", "\nrelated-party"), 1)
    spans = locate_spans(text_with_break, chunks)
    assert spans[1][0] < 40
