"""
Multi-Hop Hybrid RAG System
"""

from .data_ingestion.parser import DocumentParser, SemanticChunker, ParsedChunk
from .embeddings.vector_store import HybridVectorStore, EmbeddingModel
from .knowledge_graph.extractor import KnowledgeGraphExtractor, Entity, Relationship
from .agents.query_router import QueryRouterAgent, DecomposedQuery, SubQuery
from .rerankers.crag import CRAGPipeline, RerankedResult, NLIHallucinationChecker
from .pipeline.rag_pipeline import MultiHopHybridRAG, RAGResponse, EvaluationPipeline

__version__ = "0.1.0"
__all__ = [
    "DocumentParser",
    "SemanticChunker",
    "ParsedChunk",
    "HybridVectorStore",
    "EmbeddingModel",
    "KnowledgeGraphExtractor",
    "Entity",
    "Relationship",
    "QueryRouterAgent",
    "DecomposedQuery",
    "SubQuery",
    "CRAGPipeline",
    "RerankedResult",
    "NLIHallucinationChecker",
    "MultiHopHybridRAG",
    "RAGResponse",
    "EvaluationPipeline",
]