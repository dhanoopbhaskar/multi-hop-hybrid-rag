"""Tests for DoclingDocument-based parsing."""

from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.items.table.table_data import TableCell, TableData

from src.data_ingestion.parser import DocumentParser


def _heading(doc, text, level):
    doc.add_heading(text, level=level)


def test_extract_sections_builds_heading_hierarchy():
    doc = DoclingDocument(name="synthetic")
    _heading(doc, "Item 1. Business", 1)
    doc.add_text(
        label="paragraph",
        text="Company A reported revenue of $1B in 2023.",
    )
    _heading(doc, "Item 1A. Risk Factors", 2)
    doc.add_text(label="paragraph", text="Supply chain risk may affect results.")
    _heading(doc, "Item 2. Properties", 1)
    doc.add_text(label="paragraph", text="The company owns two factories.")

    chunks = DocumentParser().extract_sections(doc, "doc1")

    assert [chunk.metadata["heading"] for chunk in chunks] == [
        "Item 1. Business",
        "Item 1A. Risk Factors",
        "Item 2. Properties",
    ]
    assert chunks[0].parent_section is None
    assert chunks[1].parent_section == chunks[0].section_id
    assert chunks[2].parent_section is None
    assert "revenue of $1B" in chunks[0].text
    assert chunks[0].metadata["level"] == 1


def test_extract_sections_uses_preamble_section_before_first_heading():
    doc = DoclingDocument(name="synthetic")
    doc.add_text(label="paragraph", text="Cover page content.")
    _heading(doc, "Introduction", 1)
    doc.add_text(label="paragraph", text="Body content.")

    chunks = DocumentParser().extract_sections(doc, "doc1")

    assert [chunk.text for chunk in chunks] == [
        "Cover page content.",
        "Introduction\nBody content.",
    ]
    assert chunks[0].metadata["heading"] is None


def test_tables_are_rendered_as_markdown():
    cells = []
    for text, row, col, is_header in [
        ("Year", 0, 0, True),
        ("Revenue", 0, 1, True),
        ("2023", 1, 0, False),
        ("$1B", 1, 1, False),
    ]:
        cells.append(
            TableCell(
                text=text,
                start_row_offset_idx=row,
                end_row_offset_idx=row + 1,
                start_col_offset_idx=col,
                end_col_offset_idx=col + 1,
                column_header=is_header,
            )
        )

    doc = DoclingDocument(name="synthetic")
    _heading(doc, "Financials", 1)
    doc.add_table(
        data=TableData(table_cells=cells, num_rows=2, num_cols=2)
    )

    chunks = DocumentParser().extract_sections(doc, "doc1")

    assert "Year" in chunks[0].text
    assert "2023" in chunks[0].text
    assert "$1B" in chunks[0].text


def test_table_extraction_can_be_disabled():
    cells = [
        TableCell(
            text="value",
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
        )
    ]
    doc = DoclingDocument(name="synthetic")
    _heading(doc, "Financials", 1)
    doc.add_table(data=TableData(table_cells=cells, num_rows=1, num_cols=1))

    chunks = DocumentParser(extract_tables=False).extract_sections(doc, "doc1")

    assert "value" not in chunks[0].text
