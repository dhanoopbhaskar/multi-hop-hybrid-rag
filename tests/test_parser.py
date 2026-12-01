"""Tests for document parser."""

import pytest
from pathlib import Path
from src.data_ingestion.parser import DocumentParser, SemanticChunker, ParsedChunk


class TestDocumentParser:
    """Tests for DocumentParser class."""
    
    def test_parser_initialization(self):
        """Test parser can be initialized."""
        parser = DocumentParser()
        assert parser is not None
    
    def test_chunker_initialization(self):
        """Test chunker can be initialized."""
        chunker = SemanticChunker(chunk_size=256, chunk_overlap=50)
        assert chunker.chunk_size == 256
        assert chunker.chunk_overlap == 50

    def test_chunker_prefixes_heading_on_later_chunks(self):
        """Later child chunks retain their section heading for retrieval."""
        chunker = SemanticChunker(chunk_size=40, chunk_overlap=5)
        chunk = ParsedChunk(
            doc_id="doc",
            section_id="sec_1",
            chunk_id="chunk_1",
            text="word " * 300,
            chunk_index=0,
            metadata={
                "heading": "Item 7. MD&A",
                "doc_title": "Example Corp 10-K",
            },
        )

        children = chunker.chunk_section(chunk)

        assert len(children) > 1
        assert children[1].text.startswith("Example Corp 10-K")
        assert "Item 7. MD&A" in children[1].text
        assert children[0].text.startswith("Example Corp 10-K")


class TestParsedChunk:
    """Tests for ParsedChunk dataclass."""
    
    def test_chunk_creation(self):
        """Test creating a ParsedChunk."""
        chunk = ParsedChunk(
            doc_id="test_doc",
            section_id="sec_1",
            chunk_id="chunk_1",
            text="Test content",
            chunk_index=0
        )
        
        assert chunk.doc_id == "test_doc"
        assert chunk.text == "Test content"
        assert chunk.to_dict()["doc_id"] == "test_doc"
    
    def test_chunk_with_metadata(self):
        """Test chunk with metadata."""
        chunk = ParsedChunk(
            doc_id="test",
            section_id="sec_1",
            chunk_id="chunk_1",
            text="Test",
            chunk_index=0,
            page_number=1,
            metadata={"heading": "Introduction"}
        )
        
        assert chunk.page_number == 1
        assert chunk.metadata["heading"] == "Introduction"