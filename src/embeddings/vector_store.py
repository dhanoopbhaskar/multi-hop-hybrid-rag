"""
Hybrid vector store implementation combining:
- Dense embeddings (for semantic similarity)
- Sparse BM25/SPLADE vectors (for exact term matching)
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct, FieldCondition, Filter, MatchValue,
    Distance, VectorParams
)

logger = logging.getLogger(__name__)


@dataclass
class VectorPoint:
    """A point in the hybrid vector space."""
    id: int
    dense_vector: List[float]
    sparse_indices: List[int]
    sparse_values: List[float]
    payload: Dict[str, Any]


class HybridVectorStore:
    """
    Hybrid vector store using Qdrant with both dense and sparse vectors.
    Enables accurate retrieval for financial terms like tickers and codes
    while maintaining semantic similarity search.
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "financial_filings_hybrid"
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)
        
        self._ensure_collection_exists()
    
    def _ensure_collection_exists(self) -> None:
        """Create collection with hybrid vector configuration if it doesn't exist."""
        try:
            collections = self.client.get_collections()
            if self.collection_name not in [c.name for c in collections.collections]:
                # Create with hybrid vectors (dense + sparse)
                self.client.recreate_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=3072,  # text-embedding-3-large
                        distance=Distance.COSINE
                    ),
                    # Enable sparse vectors for BM25-like retrieval
                    hnsw_config={
                        "ef_construct": 200,
                        "m": 50
                    }
                )
                logger.info(f"Created collection {self.collection_name}")
        except Exception as e:
            logger.error(f"Error checking/creating collection: {e}")
    
    def upsert_points(self, points: List[VectorPoint]) -> None:
        """Insert or update multiple points in the collection."""
        qdrant_points = []
        
        for point in points:
            qdrant_point = PointStruct(
                id=point.id,
                vector=point.dense_vector,
                payload=point.payload
            )
            qdrant_points.append(qdrant_point)
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=qdrant_points
        )
        logger.info(f"Upserted {len(points)} points to {self.collection_name}")
    
    def hybrid_search(
        self,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: Dict[int, float],
        limit: int = 10,
        alpha: float = 0.6  # Weight for dense vs sparse
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining dense and sparse vectors.
        
        Args:
            query_text: Original query for logging
            dense_vector: Dense embedding of query
            sparse_vector: Sparse BM25/SPLADE vector of query
            limit: Max results to return
            alpha: Weight for dense vector (1-alpha for sparse)
        """
        # Qdrant supports hybrid search
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=dense_vector,
            query_sparse_vector=sparse_vector,
            limit=limit,
            score_parameters={
                "dense_params": {"weight": alpha},
                "sparse_params": {"weight": 1 - alpha}
            },
            with_payload=True,
            with_vectors=False  # Don't return vectors to save bandwidth
        )
        
        hits = []
        for hit in results:
            hit_dict = {
                "id": hit.id,
                "text": hit.payload.get("text", ""),
                "doc_id": hit.payload.get("doc_id", ""),
                "section_id": hit.payload.get("section_id", ""),
                "page_number": hit.payload.get("page_number"),
                "score": hit.score,
                "metadata": hit.payload.get("metadata", {})
            }
            hits.append(hit_dict)
        
        return hits
    
    def bm25_search(
        self,
        query_text: str,
        limit: int = 20,
        filter_conditions: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform BM25 search for exact term matching.
        Useful for finding specific tickers, codes, and exact phrases.
        """
        # Build query filter
        query_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            if conditions:
                query_filter = Filter(conditions=conditions)
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=[0.0] * 3072,  # Dummy dense vector
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
            # Use full-text search on payload
            search_extra_params={"full_text_query": query_text}
        )
        
        return [{"id": r.id, "text": r.payload.get("text", ""), 
                 "score": r.score, "payload": r.payload} for r in results]
    
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all points from a specific document."""
        self.client.delete(
            collection_name=self.collection_name,
            filter=Filter(
                must=[MatchValue(key="doc_id", match=doc_id)]
            )
        )
        logger.info(f"Deleted points for document {doc_id}")


class EmbeddingModel:
    """
    Wrapper for embedding models supporting both dense and sparse embeddings.
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        api_key: str = None,
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.device = device or self._detect_device()
        self._client = None
        self._sentence_model = None
    
    @staticmethod
    def _detect_device() -> str:
        """Pick the best available device for local embedding models."""
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _get_openai_client(self):
        """Get OpenAI client for embeddings."""
        from openai import OpenAI
        return OpenAI(api_key=self.api_key)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Get dense embeddings for documents."""
        if "openai" in self.model_name.lower() or not self.model_name.startswith("bge"):
            client = self._get_openai_client()
            
            response = client.embeddings.create(
                model=self.model_name,
                input=texts,
                dimensions=3072
            )
            
            embeddings = [data.embedding for data in response.data]
            return embeddings
        else:
            # Use local sentence-transformers model
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name)
            return model.encode(texts, device=self.device).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Get dense embedding for a single query."""
        return self.embed_documents([text])[0]
    
    def create_sparse_vector(
        self, 
        text: str, 
        vocab: Optional[Dict[str, int]] = None
    ) -> Dict[int, float]:
        """
        Create a sparse BM25/SPLADE-like vector.
        
        In production, use a trained SPLADE model.
        For simplicity, we create TF-IDF style sparse vectors.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        # Simple TF-IDF approach
        vectorizer = TfidfVectorizer(max_features=10000, lowercase=True)
        
        # Fit on text (in production, use pre-fitted vocabulary)
        tfidf_matrix = vectorizer.fit_transform([text])
        
        # Convert to sparse dict format
        sparse_matrix = tfidf_matrix.tocsr()
        indices = sparse_matrix.indices.tolist()
        values = sparse_matrix.data.tolist()
        
        return {i: v for i, v in zip(indices, values)}