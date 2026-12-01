"""
Layout-aware document parser using Docling for financial documents.
Preserves tables, footnotes, and section hierarchies.
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass
from pathlib import Path
import logging

if TYPE_CHECKING:
    # Parsing dependencies are only needed at runtime when a document is
    # actually parsed, so keep them out of import time. This also keeps the
    # parser importable for unit tests when Docling is not installed.
    from docling_core.types.doc import DoclingDocument

    Document = DoclingDocument
    Section = Any

logger = logging.getLogger(__name__)


@dataclass
class ParsedChunk:
    """Represents a parsed document chunk with metadata."""
    doc_id: str
    section_id: str
    chunk_id: str
    text: str
    chunk_index: int
    parent_section: Optional[str] = None
    metadata: Dict[str, Any] = None
    bbox: Optional[tuple] = None  # For table/chart positions
    page_number: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "section_id": self.section_id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "parent_section": self.parent_section,
            "metadata": self.metadata or {},
            "bbox": self.bbox,
            "page_number": self.page_number,
        }


class DocumentParser:
    """
    Parses PDF/Word documents using Docling while preserving:
    - Table structures (as Markdown/HTML)
    - Section hierarchies (parent-child relationships)
    - Footnotes and citations
    - Page-level metadata
    """
    
    def __init__(self, preserve_images: bool = True, extract_tables: bool = True):
        self.preserve_images = preserve_images
        self.extract_tables = extract_tables
    
    def parse_document(self, file_path: Path) -> Document:
        """Parse a document file using Docling."""
        from docling.document_converter import DocumentConverter
        
        converter = DocumentConverter()
        result = converter.convert(file_path)
        return result.document
    
    def extract_sections(
        self, 
        doc: Document, 
        doc_id: str
    ) -> List[ParsedChunk]:
        """Extract hierarchical sections with proper parent-child relationships."""
        chunks = []
        chunk_counter = 0
        
        def process_section(section: Section, parent_id: Optional[str] = None):
            nonlocal chunk_counter
            
            # Get section text content
            section_text = self._get_section_text(section)
            
            # Create chunk for this section
            section_id = f"{doc_id}_sec_{section.uuid}"
            chunk = ParsedChunk(
                doc_id=doc_id,
                section_id=section_id,
                chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                text=section_text,
                chunk_index=chunk_counter,
                parent_section=parent_id,
                metadata={
                    "heading": section.heading,
                    "level": section.level,
                    "page_number": section.page_number,
                },
                page_number=section.page_number,
            )
            chunks.append(chunk)
            chunk_counter += 1
            
            # Process child sections recursively
            for child in section.children:
                process_section(child, section_id)
        
        # Process root sections
        for section in doc.sections:
            process_section(section)
        
        return chunks
    
    def _get_section_text(self, section: Section) -> str:
        """Extract text from a section, handling tables as markdown."""
        texts = []
        
        # Add heading
        if section.heading:
            texts.append(f"### {section.heading}\n")
        
        # Add text blocks
        for block in section.blocks:
            if block.text:
                texts.append(block.text)
        
        # Add tables as markdown
        if self.extract_tables and hasattr(section, 'tables'):
            for table in section.tables:
                table_md = self._table_to_markdown(table)
                texts.append(f"\n{table_md}\n")
        
        return "\n".join(texts)
    
    def _table_to_markdown(self, table) -> str:
        """Convert a Docling table to markdown format."""
        lines = []
        
        # Header row
        if table.headers:
            lines.append("| " + " | ".join(str(h) for h in table.headers) + " |")
            lines.append("|" + "|".join(["---" for _ in table.headers]) + "|")
        
        # Data rows
        for row in table.rows:
            lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
        
        return "\n".join(lines)


class SemanticChunker:
    """
    Creates semantic child chunks (256 tokens) while preserving
    references to parent sections (1024+ tokens) for context.
    """
    
    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 50,
        parent_chunk_size: int = 1024
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.parent_chunk_size = parent_chunk_size
    
    def chunk_section(self, chunk: ParsedChunk) -> List[ParsedChunk]:
        """
        Split a section chunk into smaller child chunks.
        Returns child chunks with parent reference preserved.
        """
        import tiktoken
        
        if not chunk.text:
            return []
        
        # Simple token-based chunking for now
        # In production, use semantic-aware chunking
        encoder = tiktoken.get_encoding("cl100k_base")
        tokens = encoder.encode(chunk.text)
        
        child_chunks = []
        start = 0
        child_idx = 0
        
        while start < len(tokens):
            # Get chunk window
            end = min(start + self.chunk_size, len(tokens))
            
            # Decode back to text
            chunk_text = encoder.decode(tokens[start:end])
            
            # Create child chunk
            child = ParsedChunk(
                doc_id=chunk.doc_id,
                section_id=f"{chunk.section_id}_child",
                chunk_id=f"{chunk.doc_id}_c{child_idx}",
                text=chunk_text,
                chunk_index=child_idx,
                parent_section=chunk.section_id,
                page_number=chunk.page_number,
            )
            child_chunks.append(child)
            
            # Move window with overlap
            start = end - self.chunk_overlap
            child_idx += 1
        
        return child_chunks