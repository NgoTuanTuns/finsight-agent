import pytest

from finsight.ingestion.chunker import FixedSizeChunker, TableAwareChunker
from finsight.ingestion.parser import PageDocument


@pytest.fixture
def sample_page() -> PageDocument:
    header = "3M Company and Subsidiaries\nConsolidated Statement of Income\n(Dollars in millions)"
    body_text = " ".join(f"word{i}" for i in range(500))

    table_rows = [f"| Metric {i} | ${1000 + i} | ${900 + i} |" for i in range(80)]
    big_table = "| Metric | FY2022 | FY2021 |\n| --- | --- | --- |\n" + "\n".join(
        table_rows
    )

    return PageDocument(
        doc_name="3M_2022_10K",
        page=47,
        text=f"{header}\n{body_text}",
        company="3M",
        fiscal_year=2022,
        tables=[big_table],
    )


def test_fixed_chunker_splits_text(sample_page: PageDocument):
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_page(sample_page)
    assert len(chunks) > 1


def test_table_aware_chunker_never_splits_table(sample_page: PageDocument):
    chunker = TableAwareChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_page(sample_page)

    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "| Metric 0 |" in table_chunks[0].text
    assert "| Metric 79 |" in table_chunks[0].text
    assert "(Dollars in millions)" in table_chunks[0].text


def test_table_aware_chunker_preserves_metadata(sample_page: PageDocument):
    chunker = TableAwareChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_page(sample_page)

    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    assert len(table_chunks) > 0
    assert len(text_chunks) > 0
    for c in chunks:
        assert c.doc_name == "3M_2022_10K"
        assert c.company == "3M"
        assert c.fiscal_year == 2022
        assert c.page == 47
