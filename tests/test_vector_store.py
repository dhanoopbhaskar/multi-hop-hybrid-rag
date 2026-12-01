"""Tests for the Qdrant 1.20 hybrid store and embedding wrapper."""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.embeddings.vector_store import (
    EmbeddingModel,
    HybridVectorStore,
    VectorPoint,
    text_to_sparse_vector,
)


def _point(point_id, vector, text, doc_id):
    sparse = text_to_sparse_vector(text)
    return VectorPoint(
        id=point_id,
        dense_vector=vector,
        sparse_indices=list(sparse.keys()),
        sparse_values=list(sparse.values()),
        payload={
            "text": text,
            "doc_id": doc_id,
            "section_id": f"{doc_id}_sec",
            "page_number": 1,
            "metadata": {},
        },
    )


def _store(collection="test_hybrid"):
    client = QdrantClient(location=":memory:")
    return HybridVectorStore(
        client=client,
        collection_name=collection,
        vector_size=4,
    )


def test_collection_uses_named_dense_and_sparse_vectors():
    store = _store()
    info = store.client.get_collection(store.collection_name)

    assert isinstance(info.config.params.vectors, dict)
    assert "dense" in info.config.params.vectors
    assert "sparse" in info.config.params.sparse_vectors


def test_legacy_unnamed_collection_is_migrated():
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="legacy",
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    HybridVectorStore(
        client=client,
        collection_name="legacy",
        vector_size=4,
        recreate_on_schema_mismatch=True,
    )

    info = client.get_collection("legacy")
    assert isinstance(info.config.params.vectors, dict)
    assert "dense" in info.config.params.vectors
    assert "sparse" in info.config.params.sparse_vectors


def test_hybrid_search_and_bm25_search_work():
    store = _store()
    store.upsert_points(
        [
            _point(1, [1, 0, 0, 0], "Company A revenue was $1B in 2023", "a"),
            _point(2, [0, 1, 0, 0], "Supply chain risk disclosure", "b"),
        ]
    )

    sparse = text_to_sparse_vector("Company A revenue 2023")
    hits = store.hybrid_search(
        "Company A revenue 2023",
        [1, 0, 0, 0],
        sparse,
        limit=1,
    )
    assert hits[0]["id"] == 1
    assert hits[0]["text"].startswith("Company A revenue")

    lexical = store.bm25_search("supply chain", limit=1)
    assert lexical[0]["id"] == 2

    weighted = store.hybrid_search(
        "Company A revenue 2023",
        [1, 0, 0, 0],
        sparse,
        limit=2,
        alpha=0.9,
    )
    assert weighted[0]["id"] == 1


def test_hybrid_search_filter_and_delete():
    store = _store()
    store.upsert_points(
        [
            _point(1, [1, 0, 0, 0], "Company A revenue", "a"),
            _point(2, [1, 0, 0, 0], "Company B revenue", "b"),
        ]
    )
    sparse = text_to_sparse_vector("revenue")

    hits = store.hybrid_search(
        "revenue",
        [1, 0, 0, 0],
        sparse,
        limit=5,
        filter_conditions={"doc_id": "b"},
    )
    assert [hit["id"] for hit in hits] == [2]

    store.delete_by_doc_id("b")
    assert [hit["id"] for hit in store.bm25_search("revenue", limit=5)] == [1]


def test_sparse_vectors_are_stable_across_documents_and_queries():
    document = text_to_sparse_vector("Company A revenue 2023")
    query = text_to_sparse_vector("company a revenue 2023")

    assert document == query
    assert text_to_sparse_vector("") == {}
    assert all(index >= 0 for index in document)


def test_embedding_provider_uses_native_ollama_dimension():
    model = EmbeddingModel(model_name="nomic-embed-text", provider="ollama")

    assert model.provider == "ollama"
    assert model.dimension == 768
    assert model.base_url.endswith("/v1")


def test_embedding_provider_is_inferred_from_known_model_names():
    assert (
        EmbeddingModel._infer_provider("text-embedding-3-small")
        == "openai"
    )
    assert (
        EmbeddingModel._infer_provider("BAAI/bge-small-en-v1.5") == "local"
    )
    assert EmbeddingModel._infer_provider("mxbai-embed-large") == "ollama"


def test_embedding_model_batches_openai_compatible_requests():
    class _Response:
        def __init__(self, data):
            self.data = data

    class _Embeddings:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return _Response(
                [
                    type("D", (), {"index": index, "embedding": [float(index)]})
                    for index, _ in enumerate(kwargs["input"])
                ]
            )

    class _Client:
        def __init__(self):
            self.embeddings = _Embeddings()

    model = EmbeddingModel(
        model_name="nomic-embed-text",
        provider="ollama",
        batch_size=2,
    )
    model._client = _Client()

    vectors = model.embed_documents(["a", "b", "c"])

    assert vectors == [[0.0], [1.0], [0.0]]
    assert [call["input"] for call in model._client.embeddings.calls] == [
        ["a", "b"],
        ["c"],
    ]
