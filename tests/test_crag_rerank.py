"""Tests for the CRAG reranker fallback."""

from src.rerankers.crag import (
    CRAGPipeline,
    _heading_boost,
    _lexical_overlap_score,
)


def _pipeline_without_cross_encoder() -> CRAGPipeline:
    # Avoid loading a heavyweight sentence-transformers model in unit tests.
    pipeline = CRAGPipeline.__new__(CRAGPipeline)
    pipeline.llm_client = object()
    pipeline.reranker_model = "unused"
    pipeline.reranker = None
    return pipeline


def test_lexical_overlap_prefers_answer_chunk():
    query = "What total revenue did Apple Inc. report for fiscal year 2026?"
    answer_chunk = (
        "Company: Apple Inc. Total revenue: $478.834 billion "
        "for fiscal year 2026."
    )
    title_chunk = "Apple Inc. 10-K for fiscal year 2026"

    assert _lexical_overlap_score(query, answer_chunk) > _lexical_overlap_score(
        query, title_chunk
    )


def test_lexical_overlap_prefers_matching_company():
    query = "What was Apple Inc.'s research and development expense?"
    apple_chunk = (
        "Apple Inc. Research and development expense: $45.765 billion."
    )
    microsoft_chunk = (
        "MICROSOFT CORP Research and development expenses include "
        "technology development costs."
    )

    assert _lexical_overlap_score(query, apple_chunk) > _lexical_overlap_score(
        query, microsoft_chunk
    )


def test_lexical_overlap_rewards_pmid_match():
    query = "What was the objective of PMID 42976418?"
    matching = "Trial (PMID 42976418) Background and Objective: ..."
    other = "Trial (PMID 42982016) Background and Objective: ..."

    assert _lexical_overlap_score(query, matching) > _lexical_overlap_score(
        query, other
    )


def test_heading_boost_prioritises_financial_highlights():
    assert _heading_boost(
        "What was Apple's research and development expense?",
        "Financial Highlights (XBRL company facts)",
    ) >= 0.2
    assert (
        _heading_boost(
            "What are the main risk factors?",
            "Financial Highlights (XBRL company facts)",
        )
        == 0.0
    )


def test_heading_boost_prioritises_objective_section():
    assert _heading_boost(
        "What was the stated objective of PMID 1?",
        "Background and Objective",
    ) >= 0.2


def test_fallback_reranker_surfaces_answer_over_common_word_chunk():
    pipeline = _pipeline_without_cross_encoder()
    query = "What total revenue did Apple Inc. report for fiscal year 2026?"
    results = [
        {
            "id": "title",
            "text": "Apple Inc. 10-K for fiscal year 2026",
            "score": 0.4,
        },
        {
            "id": "unrelated",
            "text": "Total headcount increased in 2026.",
            "score": 0.35,
        },
        {
            "id": "answer",
            "text": (
                "Company: Apple Inc. Total revenue: $478.834 billion "
                "for fiscal year 2026."
            ),
            "score": 0.28,
        },
    ]

    reranked = pipeline.rerank(query, results, top_k=3)

    assert reranked[0].id == "answer"
