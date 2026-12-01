"""
Hybrid vector store implementation combining:
- Dense embeddings (for semantic similarity)
- Sparse lexical vectors (for exact term matching)

The store targets qdrant-client >= 1.10 (including 1.20), where hybrid retrieval
is expressed with named dense/sparse vectors, ``query_points`` and prefetch
fusion instead of the removed ``search``/``query_sparse_vector`` API.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    PointStruct,
    Prefetch,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Sparse indices in Qdrant are unsigned 32-bit integers. Keep values below 2**31
# so they are also safe in signed integer client bindings.
_SPARSE_INDEX_SPACE = 2**31 - 1
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_lexical(text: str) -> List[str]:
    """Tokenise text for the sparse lexical representation."""
    return _TOKEN_RE.findall((text or "").lower())


def text_to_sparse_vector(
    text: str,
    *,
    include_bigrams: bool = True,
) -> Dict[int, float]:
    """
    Convert text into a deterministic sparse vector.

    A stable hash maps each token (and optionally token bigrams) to an index, so
    document and query vectors share the same index space without fitting a
    vocabulary. Term weights are sublinear TF weights, which behave like the
    lexical component of BM25 for exact term/ticker matching.
    """
    tokens = tokenize_lexical(text)
    if not tokens:
        return {}

    terms: Counter[str] = Counter(tokens)
    if include_bigrams and len(tokens) > 1:
        terms.update(
            f"{left}_{right}" for left, right in zip(tokens, tokens[1:])
        )

    hashed: Dict[int, float] = {}
    for term, count in terms.items():
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "big") % _SPARSE_INDEX_SPACE
        hashed[index] = hashed.get(index, 0.0) + (1.0 + math.log(count))

    return dict(sorted(hashed.items()))


def _weighted_reciprocal_rank_fusion(
    responses: List[List[ScoredPoint]],
    weights: List[float],
    limit: int,
    ranking_constant_k: float = 2.0,
) -> List[ScoredPoint]:
    """Client-side weighted RRF used when a custom dense/sparse alpha is set."""
    scores: Dict[Any, float] = {}
    points: Dict[Any, ScoredPoint] = {}

    for response, weight in zip(responses, weights):
        if weight <= 0:
            continue
        for rank, point in enumerate(response):
            point_id = point.id
            scores[point_id] = scores.get(point_id, 0.0) + weight / (
                ranking_constant_k + rank
            )
            points.setdefault(point_id, point)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    result: List[ScoredPoint] = []
    for point_id, score in ordered[:limit]:
        point = points[point_id]
        point.score = score
        result.append(point)
    return result


@dataclass
class VectorPoint:
    """A point in the hybrid vector space."""

    id: Union[int, str]
    dense_vector: List[float]
    sparse_indices: List[int]
    sparse_values: List[float]
    payload: Dict[str, Any]


class HybridVectorStore:
    """
    Hybrid vector store using Qdrant with named dense and sparse vectors.

    Enables accurate retrieval for financial terms like tickers and codes while
    maintaining semantic similarity search.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "financial_filings_hybrid",
        vector_size: int = 3072,
        *,
        client: Optional[QdrantClient] = None,
        recreate_on_schema_mismatch: bool = True,
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.vector_size = int(vector_size)
        self.recreate_on_schema_mismatch = recreate_on_schema_mismatch
        self.client = client or QdrantClient(
            host=host,
            port=port,
            # Bulk ingestion of large filings can exceed the client's short
            # default request timeout.
            timeout=120,
        )

        self._ensure_collection_exists()

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------
    def _ensure_collection_exists(self) -> None:
        """Create or migrate the collection to the named dense+sparse schema."""
        existing = {c.name for c in self.client.get_collections().collections}

        if self.collection_name not in existing:
            self._create_collection(recreate=False)
            logger.info("Created hybrid collection %s", self.collection_name)
            return

        info = self.client.get_collection(self.collection_name)
        if self._schema_matches(info):
            return

        message = (
            f"Collection {self.collection_name!r} does not use the expected "
            f"named dense({self.vector_size})+sparse schema."
        )
        if not self.recreate_on_schema_mismatch:
            raise ValueError(
                message
                + " Recreate it or pass recreate_on_schema_mismatch=True."
            )

        logger.warning("%s Recreating the collection.", message)
        self._create_collection(recreate=True)
        logger.info("Recreated hybrid collection %s", self.collection_name)

    def _schema_matches(self, info: Any) -> bool:
        params = getattr(getattr(info, "config", None), "params", None)
        if params is None:
            return False

        vectors = getattr(params, "vectors", None)
        sparse_vectors = getattr(params, "sparse_vectors", None)

        if not isinstance(vectors, dict) or DENSE_VECTOR_NAME not in vectors:
            return False
        if getattr(vectors[DENSE_VECTOR_NAME], "size", None) != self.vector_size:
            return False
        if not sparse_vectors or SPARSE_VECTOR_NAME not in sparse_vectors:
            return False
        if (
            getattr(
                sparse_vectors[SPARSE_VECTOR_NAME], "modifier", None
            )
            != Modifier.IDF
        ):
            return False
        return True

    def _create_collection(self, recreate: bool) -> None:
        if recreate:
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                # IDF weighting makes rare terms (PMID, ticker, RFC number)
                # dominate common words in the lexical branch.
                SPARSE_VECTOR_NAME: SparseVectorParams(
                    modifier=Modifier.IDF
                ),
            },
            hnsw_config={"ef_construct": 200, "m": 50},
        )

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def upsert_points(self, points: List[VectorPoint]) -> None:
        """Insert or update multiple points in the collection."""
        if not points:
            return

        qdrant_points = []
        for point in points:
            if len(point.dense_vector) != self.vector_size:
                raise ValueError(
                    f"Point {point.id!r} has dense dimension "
                    f"{len(point.dense_vector)}, expected {self.vector_size}. "
                    "Check EMBEDDING_DIM / EMBEDDING_MODEL."
                )

            vector: Dict[str, Any] = {DENSE_VECTOR_NAME: point.dense_vector}
            if point.sparse_indices:
                vector[SPARSE_VECTOR_NAME] = SparseVector(
                    indices=point.sparse_indices,
                    values=point.sparse_values,
                )

            qdrant_points.append(
                PointStruct(
                    id=point.id,
                    vector=vector,
                    payload=point.payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=qdrant_points,
        )
        logger.info(
            "Upserted %s points to %s", len(points), self.collection_name
        )

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all points from a specific document."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchValue(value=doc_id),
                    )
                ]
            ),
        )
        logger.info("Deleted points for document %s", doc_id)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def hybrid_search(
        self,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: Dict[int, float],
        limit: int = 10,
        alpha: float = 0.6,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid retrieval with Qdrant dense+sparse prefetch fusion.

        Args:
            query_text: Original query (kept for logging/back-compat).
            dense_vector: Dense embedding of the query.
            sparse_vector: Sparse lexical vector of the query.
            limit: Maximum number of results to return.
            alpha: Dense weight in [0, 1]. With the default 0.5 the request uses
                Qdrant's native RRF fusion. Other values use weighted reciprocal
                rank fusion client-side so alpha remains meaningful.
            filter_conditions: Optional exact-match payload filters.
        """
        query_filter = self._build_filter(filter_conditions)

        if not dense_vector and not sparse_vector:
            return []

        if not dense_vector:
            return self.bm25_search(
                query_text,
                limit=limit,
                filter_conditions=filter_conditions,
                sparse_vector=sparse_vector,
            )

        if not sparse_vector:
            return self._dense_search(
                dense_vector,
                limit=limit,
                query_filter=query_filter,
            )

        alpha = min(1.0, max(0.0, float(alpha)))
        sparse_query = SparseVector(
            indices=list(sparse_vector.keys()),
            values=list(sparse_vector.values()),
        )
        candidate_limit = max(limit * 3, limit)

        if abs(alpha - 0.5) < 1e-9:
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    Prefetch(
                        query=dense_vector,
                        using=DENSE_VECTOR_NAME,
                        limit=candidate_limit,
                    ),
                    Prefetch(
                        query=sparse_query,
                        using=SPARSE_VECTOR_NAME,
                        limit=candidate_limit,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            points = response.points
        else:
            dense_response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
                with_vectors=False,
            )
            sparse_response = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_query,
                using=SPARSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
                with_vectors=False,
            )
            points = _weighted_reciprocal_rank_fusion(
                [dense_response.points, sparse_response.points],
                weights=[alpha, 1.0 - alpha],
                limit=limit,
            )

        return [self._point_to_hit(point) for point in points]

    def bm25_search(
        self,
        query_text: str,
        limit: int = 20,
        filter_conditions: Optional[Dict[str, Any]] = None,
        sparse_vector: Optional[Dict[int, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform lexical/sparse search for exact term matching.

        This is the sparse-only branch of hybrid retrieval. It is useful for
        finding specific tickers, codes and exact phrases.
        """
        sparse = sparse_vector or text_to_sparse_vector(query_text)
        if not sparse:
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=SparseVector(
                indices=list(sparse.keys()),
                values=list(sparse.values()),
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=self._build_filter(filter_conditions),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return [
            {
                "id": point.id,
                "text": (point.payload or {}).get("text", ""),
                "score": point.score,
                "payload": point.payload or {},
            }
            for point in response.points
        ]

    def _dense_search(
        self,
        dense_vector: List[float],
        limit: int,
        query_filter: Optional[Filter] = None,
    ) -> List[Dict[str, Any]]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [self._point_to_hit(point) for point in response.points]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_filter(
        filter_conditions: Optional[Dict[str, Any]]
    ) -> Optional[Filter]:
        if not filter_conditions:
            return None

        conditions = []
        for key, value in filter_conditions.items():
            if isinstance(value, (list, tuple, set)):
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchAny(any=list(value)),
                    )
                )
            else:
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value),
                    )
                )
        return Filter(must=conditions) if conditions else None

    @staticmethod
    def _point_to_hit(point: ScoredPoint) -> Dict[str, Any]:
        payload = point.payload or {}
        return {
            "id": point.id,
            "text": payload.get("text", ""),
            "doc_id": payload.get("doc_id", ""),
            "section_id": payload.get("section_id", ""),
            "page_number": payload.get("page_number"),
            "score": point.score,
            "metadata": payload.get("metadata", {}),
        }


_OPENAI_EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

_OLLAMA_EMBEDDING_DIMS = {
    "nomic-embed-text": 768,
    "nomic-embed-text:latest": 768,
    "mxbai-embed-large": 1024,
    "mxbai-embed-large:latest": 1024,
    "all-minilm": 384,
    "all-minilm:latest": 384,
    "bge-m3": 1024,
    "bge-m3:latest": 1024,
}

_LOCAL_EMBEDDING_DIMS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-mpnet-base-v2": 768,
}


class EmbeddingModel:
    """
    Embedding wrapper supporting OpenAI, Ollama and local sentence-transformers.

    Set ``provider`` explicitly (or via ``EMBEDDING_PROVIDER``) instead of relying
    on model-name heuristics. This makes it possible to run without OpenAI
    credits by pointing at a local Ollama server:

        EMBEDDING_PROVIDER=ollama
        EMBEDDING_MODEL=nomic-embed-text
        EMBEDDING_DIM=768
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        device: Optional[str] = None,
        *,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: int = 64,
    ):
        provider_name = provider or os.getenv("EMBEDDING_PROVIDER")
        if not provider_name and model_name:
            provider_name = self._infer_provider(model_name)
        self.provider = self._normalize_provider(provider_name or "openai")
        self.model_name = (
            model_name
            or os.getenv("EMBEDDING_MODEL")
            or self._default_model_for(self.provider)
        )
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("EMBEDDING_BASE_URL")
        self.device = device or self._detect_device()
        self.batch_size = max(1, int(batch_size))
        self._dimension = self._resolve_dimension(dimension)
        self._client = None
        self._sentence_model = None

        if self.provider == "ollama" and not self.base_url:
            base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434").rstrip(
                "/"
            )
            self.base_url = f"{base}/v1"

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _infer_provider(model_name: str) -> str:
        """Backward-compatible inference when no provider is configured."""
        lower = model_name.lower()
        if lower.startswith("text-embedding") or "openai" in lower:
            return "openai"
        if any(
            name in lower
            for name in (
                "nomic-embed",
                "mxbai-embed",
                "all-minilm",
                "bge-m3",
            )
        ):
            return "ollama"
        if (
            lower.startswith(("baai/", "sentence-transformers/"))
            or "bge" in lower
            or "e5-" in lower
        ):
            return "local"
        return "openai"

    @staticmethod
    def _normalize_provider(provider: str) -> str:
        aliases = {
            "openai-compatible": "openai",
            "openai_compatible": "openai",
            "sentence-transformers": "local",
            "sentence_transformers": "local",
            "huggingface": "local",
            "hf": "local",
        }
        normalized = aliases.get(provider.lower(), provider.lower())
        if normalized not in {"openai", "ollama", "local"}:
            raise ValueError(
                f"Unsupported embedding provider {provider!r}. "
                "Use 'openai', 'ollama' or 'local'."
            )
        return normalized

    @staticmethod
    def _default_model_for(provider: str) -> str:
        return {
            "openai": "text-embedding-3-large",
            "ollama": "nomic-embed-text",
            "local": "BAAI/bge-small-en-v1.5",
        }[provider]

    def _resolve_dimension(self, explicit: Optional[int]) -> int:
        explicit = explicit or os.getenv("EMBEDDING_DIM")
        explicit_int = int(explicit) if explicit else None

        if self.provider == "openai":
            known = _OPENAI_EMBEDDING_DIMS.get(self.model_name)
            return explicit_int or known or 3072

        if self.provider == "ollama":
            # Ollama returns the model's native dimension; don't force an
            # OpenAI-sized dimension from a stale .env file.
            known = _OLLAMA_EMBEDDING_DIMS.get(self.model_name)
            if known:
                if explicit_int and explicit_int != known:
                    logger.warning(
                        "EMBEDDING_DIM=%s does not match %s (%s); using %s.",
                        explicit_int,
                        self.model_name,
                        known,
                        known,
                    )
                return known
            return explicit_int or 768

        # Local sentence-transformers: prefer a known native dimension, then
        # fall back to the model (resolved lazily by the ``dimension``
        # property) or the configured value.
        known = _LOCAL_EMBEDDING_DIMS.get(self.model_name)
        if known:
            if explicit_int and explicit_int != known:
                logger.warning(
                    "EMBEDDING_DIM=%s does not match %s (%s); using %s.",
                    explicit_int,
                    self.model_name,
                    known,
                    known,
                )
            return known
        return explicit_int or 0

    @property
    def dimension(self) -> int:
        """Embedding dimension, resolved lazily for local models."""
        if self._dimension:
            return self._dimension

        known = _OPENAI_EMBEDDING_DIMS.get(self.model_name)
        if known:
            self._dimension = known
        elif self.provider == "local":
            model = self._get_sentence_model()
            resolved = model.get_sentence_embedding_dimension()
            self._dimension = int(resolved or 384)
        else:
            self._dimension = len(self.embed_query("dimension probe"))

        return self._dimension

    @staticmethod
    def _detect_device() -> str:
        """Pick the best available device for local embedding models."""
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------
    # Backends
    # ------------------------------------------------------------------
    def _get_openai_client(self):
        """Get an OpenAI-compatible client for hosted or Ollama embeddings."""
        if self._client is None:
            from openai import OpenAI

            key = self.api_key
            if self.provider == "ollama":
                key = key or "ollama"
            if not key:
                raise ValueError(
                    "No embedding API key configured. Set OPENAI_API_KEY, or "
                    "switch to local embeddings with "
                    "EMBEDDING_PROVIDER=ollama (and start Ollama)."
                )

            kwargs: Dict[str, Any] = {"api_key": key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)

        return self._client

    def _get_sentence_model(self):
        if self._sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "Local embeddings require sentence-transformers. Install "
                    "it with `pip install sentence-transformers`, or use "
                    "EMBEDDING_PROVIDER=ollama."
                ) from exc

            self._sentence_model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
        return self._sentence_model

    def _embed_with_openai_compatible(
        self, texts: List[str]
    ) -> List[List[float]]:
        client = self._get_openai_client()
        embeddings: List[List[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "input": batch,
            }
            # Only OpenAI's v3 models accept custom dimensions. Ollama and
            # older models do not; sending it would be a 400.
            if self.provider == "openai" and self.model_name.startswith(
                "text-embedding-3"
            ):
                kwargs["dimensions"] = self.dimension

            response = client.embeddings.create(**kwargs)
            data = sorted(
                response.data,
                key=lambda item: getattr(item, "index", 0),
            )
            embeddings.extend([list(item.embedding) for item in data])

        return embeddings

    def _embed_with_sentence_transformers(
        self, texts: List[str]
    ) -> List[List[float]]:
        model = self._get_sentence_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [vector.tolist() for vector in vectors]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Get dense embeddings for documents."""
        if not texts:
            return []

        if self.provider in {"openai", "ollama"}:
            return self._embed_with_openai_compatible(texts)

        return self._embed_with_sentence_transformers(texts)

    def embed_query(self, text: str) -> List[float]:
        """Get dense embedding for a single query."""
        return self.embed_documents([text])[0]

    def create_sparse_vector(
        self,
        text: str,
        vocab: Optional[Dict[str, int]] = None,
    ) -> Dict[int, float]:
        """
        Create a sparse lexical vector from text.

        The same deterministic hash/index space is used for documents and
        queries, so the sparse branch actually matches at retrieval time.
        """
        return text_to_sparse_vector(text)

    def __repr__(self) -> str:
        return (
            f"EmbeddingModel(provider={self.provider!r}, "
            f"model={self.model_name!r}, dimension={self._dimension or 'lazy'})"
        )
