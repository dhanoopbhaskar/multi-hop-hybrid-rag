"""
Layout-aware document parser using Docling for financial documents.

Preserves tables, footnotes and section hierarchies using the real
``DoclingDocument`` model (``iterate_items``, ``SectionHeaderItem``,
``TableItem.export_to_markdown``) rather than a bespoke section API.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import logging

if TYPE_CHECKING:
    # Parsing dependencies are only needed at runtime when a document is
    # actually parsed, so keep them out of import time. This also keeps the
    # parser importable for unit tests when Docling is not installed.
    from docling_core.types.doc import DoclingDocument

    Document = DoclingDocument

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
    metadata: Optional[Dict[str, Any]] = None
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
    - Table structures (as Markdown)
    - Section hierarchies (parent-child relationships)
    - Footnotes and citations
    - Page-level metadata
    """

    def __init__(self, preserve_images: bool = True, extract_tables: bool = True):
        self.preserve_images = preserve_images
        self.extract_tables = extract_tables

    def parse_document(self, file_path: Path) -> "Document":
        """Parse a document file using Docling."""
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        return result.document

    def extract_sections(
        self,
        doc: "Document",
        doc_id: str,
    ) -> List[ParsedChunk]:
        """
        Walk a ``DoclingDocument`` in reading order and split it into heading
        sections. Nesting is derived from ``SectionHeaderItem.level`` because
        Docling stores a flat, ordered item list rather than section objects.
        """
        from docling_core.types.doc import DocItemLabel

        heading_labels = {
            DocItemLabel.TITLE,
            DocItemLabel.SECTION_HEADER,
        }

        # Each builder is a mutable section accumulator.
        builders: List[Dict[str, Any]] = []
        # Stack of (heading level, section id) for parent resolution.
        stack: List[tuple[int, str]] = []
        current: Optional[Dict[str, Any]] = None

        def new_section(
            *,
            heading: Optional[str],
            level: int,
            parent_id: Optional[str],
            page_number: Optional[int],
            bbox: Optional[tuple],
            label: Optional[str],
        ) -> Dict[str, Any]:
            section_id = f"{doc_id}_sec_{len(builders)}"
            builder = {
                "section_id": section_id,
                "heading": heading,
                "level": level,
                "parent_id": parent_id,
                "page_number": page_number,
                "bbox": bbox,
                "label": label,
                "blocks": [],
            }
            builders.append(builder)
            return builder

        for item, _depth in doc.iterate_items():
            label = getattr(item, "label", None)
            page_number, bbox = self._item_provenance(item)

            if label in heading_labels:
                heading_text = getattr(item, "text", "") or ""
                level = int(getattr(item, "level", 1) or 1)
                if label == DocItemLabel.TITLE:
                    level = 1

                # Pop siblings/children so the stack reflects document order.
                while stack and stack[-1][0] >= level:
                    stack.pop()
                parent_id = stack[-1][1] if stack else None

                current = new_section(
                    heading=heading_text,
                    level=level,
                    parent_id=parent_id,
                    page_number=page_number,
                    bbox=bbox,
                    label=getattr(label, "value", str(label)),
                )
                if heading_text:
                    current["blocks"].append(heading_text)
                stack.append((level, current["section_id"]))
                continue

            block_text = self._item_to_text(item, doc, label)
            if not block_text:
                continue

            if current is None:
                # Content before the first heading (cover page, preface, etc.).
                current = new_section(
                    heading=None,
                    level=0,
                    parent_id=None,
                    page_number=page_number,
                    bbox=bbox,
                    label=getattr(label, "value", str(label)),
                )

            current["blocks"].append(block_text)
            if current["page_number"] is None and page_number is not None:
                current["page_number"] = page_number
                current["bbox"] = bbox

        chunks: List[ParsedChunk] = []
        chunk_counter = 0
        doc_title: Optional[str] = None
        for builder in builders:
            if builder["heading"] and (
                builder["label"] == "title" or builder["level"] == 1
            ):
                doc_title = builder["heading"]
                break

        for builder in builders:
            text = "\n".join(
                block for block in builder["blocks"] if block
            ).strip()
            if not text:
                continue

            chunks.append(
                ParsedChunk(
                    doc_id=doc_id,
                    section_id=builder["section_id"],
                    chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                    text=text,
                    chunk_index=chunk_counter,
                    parent_section=builder["parent_id"],
                    metadata={
                        "heading": builder["heading"],
                        "doc_title": doc_title,
                        "level": builder["level"],
                        "page_number": builder["page_number"],
                        "docling_label": builder["label"],
                    },
                    bbox=builder["bbox"],
                    page_number=builder["page_number"],
                )
            )
            chunk_counter += 1

        return chunks

    def _item_to_text(self, item: Any, doc: "Document", label: Any) -> str:
        """Render one Docling item as text/Markdown for indexing."""
        try:
            from docling_core.types.doc import DocItemLabel
        except ImportError:  # pragma: no cover - Docling installed in runtime
            DocItemLabel = None

        if DocItemLabel is not None and label == DocItemLabel.TABLE:
            if not self.extract_tables:
                return ""
            return self._table_to_markdown(item, doc)

        if DocItemLabel is not None and label in {
            DocItemLabel.PICTURE,
            DocItemLabel.CHART,
        }:
            if not self.preserve_images:
                return ""
            return self._caption_text(item, doc)

        if DocItemLabel is not None and label in {
            DocItemLabel.PAGE_HEADER,
            DocItemLabel.PAGE_FOOTER,
        }:
            # Running headers/footers add noise to retrieval chunks.
            return ""

        text = getattr(item, "text", None)
        if not text:
            return ""

        if DocItemLabel is not None and label == DocItemLabel.LIST_ITEM:
            marker = getattr(item, "marker", None)
            return f"{marker or '-'} {text}".strip()

        return text

    def _table_to_markdown(self, table: Any, doc: Optional["Document"] = None) -> str:
        """Convert a Docling ``TableItem`` to Markdown."""
        parts: List[str] = []

        caption = self._caption_text(table, doc)
        if caption:
            parts.append(caption)

        try:
            markdown = table.export_to_markdown(doc)
        except TypeError:
            markdown = table.export_to_markdown()
        except Exception:
            logger.warning("Could not export table to markdown", exc_info=True)
            markdown = ""

        if markdown:
            parts.append(markdown)

        return "\n\n".join(parts)

    @staticmethod
    def _caption_text(item: Any, doc: Optional["Document"] = None) -> str:
        caption_text = getattr(item, "caption_text", None)
        if callable(caption_text):
            try:
                return caption_text(doc) or ""
            except Exception:
                logger.debug("Could not read Docling caption", exc_info=True)
        return ""

    @staticmethod
    def _item_provenance(item: Any) -> tuple[Optional[int], Optional[tuple]]:
        provenance = getattr(item, "prov", None) or []
        if not provenance:
            return None, None

        prov = provenance[0]
        page_number = getattr(prov, "page_no", None)
        bbox = getattr(prov, "bbox", None)
        bbox_tuple = None
        if bbox is not None:
            try:
                bbox_tuple = (bbox.l, bbox.t, bbox.r, bbox.b)
            except AttributeError:
                bbox_tuple = None
        return page_number, bbox_tuple


class SemanticChunker:
    """
    Creates semantic child chunks (256 tokens) while preserving
    references to parent sections (1024+ tokens) for context.
    """

    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 50,
        parent_chunk_size: int = 1024,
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

        encoder = tiktoken.get_encoding("cl100k_base")
        tokens = encoder.encode(chunk.text)

        child_chunks = []
        start = 0
        child_idx = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_text = encoder.decode(tokens[start:end])

            # Later chunks lose the section heading that opened the section.
            # Prefixing the document title and heading gives every child chunk
            # enough context to embed and retrieve well, especially for table
            # fragments and PubMed abstract sections that omit the PMID.
            metadata = chunk.metadata or {}
            heading = metadata.get("heading")
            doc_title = metadata.get("doc_title")
            context_lines: List[str] = []
            if doc_title and doc_title not in chunk_text[: len(doc_title) + 20]:
                context_lines.append(doc_title)
            if heading and child_idx > 0 and heading != doc_title:
                context_lines.append(heading)
            prefix = (
                "\n\n".join(context_lines) + "\n\n" if context_lines else ""
            )

            child = ParsedChunk(
                doc_id=chunk.doc_id,
                section_id=f"{chunk.section_id}_child",
                chunk_id=f"{chunk.chunk_id}_c{child_idx}",
                text=prefix + chunk_text,
                chunk_index=child_idx,
                parent_section=chunk.section_id,
                metadata={**(chunk.metadata or {}), "parent_section_id": chunk.section_id},
                bbox=chunk.bbox,
                page_number=chunk.page_number,
            )
            child_chunks.append(child)

            # Avoid an infinite loop when overlap >= chunk_size.
            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = end
            start = next_start
            child_idx += 1

        return child_chunks
