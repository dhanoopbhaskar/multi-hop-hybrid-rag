"""End-to-end tests for the RAG pipeline using in-memory fakes.

These tests exercise orchestration (routing -> retrieval -> rerank -> generation
-> hallucination check) without any external services, API keys or model
downloads. Run them with:

    python -m pytest tests/test_rag_pipeline.py -q
"""

import json

import pytest

from src.data_ingestion.parser import ParsedChunk
from src.pipeline.rag_pipeline import MultiHopHybridRAG, RAGResponse
from src.rerankers.crag import CRAGPipeline


class FakeLLM:
    """LLM stub that answers each prompt type used by the pipeline."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, temperature=None, max_tokens=None):
        self.calls.append(prompt)

        if "Decompose the following query" in prompt:
            return json.dumps({
                "sub_queries": [
                    {"question": "What was Company A revenue?", "type": "vector_search"},
                    {"question": "What was Company A R&D spend?", "type": "vector_search"},
                ]
            })
        if "relevance grader" in prompt:
            return json.dumps({
                "is_relevant": True,
                "confidence": 0.9,
                "reason": "Directly answers the query",
                "score": 0.9,
            })
        if "Rewrite the query" in prompt:
            return "Company A revenue and R&D spend by year"
        if "fact-checker" in prompt:
            return json.dumps({
                "is_supported": True,
                "confidence": 0.9,
                "evidence": "Revenue was $1B",
            })
        if "financial analyst" in prompt:
            return json.dumps({
                "answer": "Company A revenue was $1B in 2023 [1].",
                "citations": [[1]],
            })

        return "{}"


class FakeEmbeddingModel:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]

    def create_sparse_vector(self, text):
        return {0: 1.0, 1: 0.5}


class FakeVectorStore:
    def __init__(self, results=None):
        self.results = results if results is not None else [
            {
                "id": 1,
                "text": "Company A revenue was $1B in 2023.",
                "doc_id": "company_a_10k",
                "section_id": "sec_1",
                "page_number": 12,
                "score": 0.8,
                "metadata": {},
            }
        ]
        self.search_calls = 0
        self.upserted = []

    def hybrid_search(self, query_text, dense_vector, sparse_vector, limit=10, alpha=0.6):
        self.search_calls += 1
        return list(self.results)

    def upsert_points(self, points):
        self.upserted.extend(points)


class FakeKGExtractor:
    def extract_from_chunk(self, text):
        return [], []


@pytest.fixture
def rag(monkeypatch):
    """Pipeline wired with fakes; reranker loading is disabled for tests."""
    monkeypatch.setattr(
        CRAGPipeline, "_load_reranker", lambda self: setattr(self, "reranker", None)
    )

    system = MultiHopHybridRAG(
        llm_client=FakeLLM(),
        vector_store=FakeVectorStore(),
        embedding_model=FakeEmbeddingModel(),
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="password",
    )
    system._kg_extractor = FakeKGExtractor()
    return system


def test_query_returns_answer_with_citations(rag):
    response = rag.query("Compare Company A's revenue and R&D spend in 2023")

    assert isinstance(response, RAGResponse)
    assert response.answer == "Company A revenue was $1B in 2023 [1]."
    assert response.citations == ["[1]"]
    assert response.is_hallucination_free is True
    assert 0.0 <= response.confidence <= 1.0
    assert response.debug_info["query_type"] in {"multi_hop", "comparative", "temporal"}
    assert response.debug_info["sub_query_count"] == 2
    assert response.sources


def test_query_decomposes_into_multiple_sub_queries(rag):
    rag.query("Compare Company A's revenue and R&D spend in 2023")

    decompose_prompts = [
        p for p in rag.llm_client.calls if "Decompose the following query" in p
    ]
    assert decompose_prompts, "router should ask the LLM to decompose the query"


def test_query_results_are_cached(rag):
    first = rag.query("What was Company A revenue in 2023?")
    searches_after_first = rag.vector_store.search_calls

    second = rag.query("What was Company A revenue in 2023?")

    assert second is first
    assert rag.vector_store.search_calls == searches_after_first


def test_query_without_retrieval_results_still_returns(rag):
    rag.vector_store.results = []

    response = rag.query("What was Company Z revenue in 2023?")

    assert response.answer
    assert response.sources == []
    assert response.debug_info["source_count"] == 0


def test_unsupported_sub_query_types_fall_back_to_vector_search(rag):
    from src.agents.query_router import SubQuery, SubQueryType

    for query_type in (SubQueryType.SQL_QUERY, SubQueryType.TABLE_QUERY):
        searches_before = rag.vector_store.search_calls
        results = rag._execute_sub_query(
            SubQuery(
                id="sq_fallback",
                question="What was Company A revenue in 2023?",
                query_type=query_type,
                required_entities=[],
            )
        )

        assert results
        assert rag.vector_store.search_calls > searches_before


def test_balanced_rerank_keeps_each_sub_query_represented(rag):
    from src.rerankers.crag import RerankedResult

    class FakeCrags:
        def rerank(self, query, results, top_k=10):
            return [
                RerankedResult(
                    id=result["id"],
                    text=result["text"],
                    score=result.get("score", 0.5),
                    metadata={},
                )
                for result in results[:top_k]
            ]

    rag.crags = FakeCrags()
    batches = [
        (f"query {index}", [
            {"id": f"{index}-{rank}", "text": f"result {rank}"}
            for rank in range(3)
        ])
        for index in range(3)
    ]

    reranked = rag._balanced_rerank(batches, max_total=6)

    assert [item.id for item in reranked[:3]] == ["0-0", "1-0", "2-0"]
    assert len(reranked) == 6


def test_ingest_document_chunks_embeds_and_indexes(rag):
    section = ParsedChunk(
        doc_id="company_a_10k",
        section_id="sec_1",
        chunk_id="chunk_1",
        text="Company A reported revenue of $1B in fiscal year 2023.",
        chunk_index=0,
        page_number=1,
    )

    class FakeParser:
        def parse_document(self, path):
            return object()

        def extract_sections(self, doc, doc_id):
            return [section]

    class FakeChunker:
        def chunk_section(self, chunk):
            return [chunk, chunk]

    rag.parser = FakeParser()
    rag.chunker = FakeChunker()

    stats = rag.ingest_document("company_a_10k.pdf", doc_id="company_a_10k")

    assert stats["doc_id"] == "company_a_10k"
    assert stats["section_chunks"] == 1
    assert stats["child_chunks"] == 2
    assert len(rag.vector_store.upserted) == 2
    assert rag.vector_store.upserted[0].payload["doc_id"] == "company_a_10k"
