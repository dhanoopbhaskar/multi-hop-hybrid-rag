"""Tests for the dataset-driven Ragas/DeepEval evaluation pipeline."""

import json

import pandas as pd
import pytest

from src.pipeline.rag_pipeline import (
    EvaluationPipeline,
    RAGResponse,
)


class _FakeEmbeddingModel:
    def embed_query(self, text):
        return [0.1, 0.2]

    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]


class _FakeLLM:
    model = "fake-llm"

    def generate(self, prompt, temperature=None, max_tokens=None):
        return "fake answer"


class _FakeRAG:
    def __init__(self):
        self.queries = []
        self.llm_client = _FakeLLM()
        self.embedding_model = _FakeEmbeddingModel()

    def query(self, query):
        self.queries.append(query)
        return RAGResponse(
            answer=f"answer for {query}",
            sources=[
                {"text": "source one", "score": 0.9},
                {"text": "source two", "score": 0.8},
            ],
            confidence=0.9,
        )


def test_evaluate_uses_dataset_and_reports_computed_metrics(tmp_path, monkeypatch):
    dataset_path = tmp_path / "gold.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "query": "What was Company A revenue?",
                    "ground_truth": "Company A revenue was $1B.",
                },
                {
                    "question": "What was Company B revenue?",
                    "answer": "Company B revenue was $2B.",
                },
                {
                    "query": "Ignored because sample size is two",
                    "ground_truth": "unused",
                },
            ]
        )
    )

    captured = {}

    def fake_ragas(self, rows, rag_system):
        captured["rows"] = rows
        return {
            "context_precision": 0.4,
            "context_recall": 0.5,
            "faithfulness": 0.75,
            "answer_relevancy": 0.6,
        }

    monkeypatch.setattr(EvaluationPipeline, "_evaluate_with_ragas", fake_ragas)

    rag = _FakeRAG()
    pipeline = EvaluationPipeline(str(dataset_path), backend="ragas")
    metrics = pipeline.evaluate(rag, sample_size=2)

    assert rag.queries == [
        "What was Company A revenue?",
        "What was Company B revenue?",
    ]
    assert len(captured["rows"]) == 2
    assert captured["rows"][0]["contexts"] == ["source one", "source two"]
    assert metrics.context_precision == 0.4
    assert metrics.context_recall == 0.5
    assert metrics.faithfulness == 0.75
    assert metrics.answer_relevance == 0.6
    assert metrics.hallucination_rate == pytest.approx(0.25)
    assert pipeline.metrics_history[-1]["num_samples"] == 2


def test_load_samples_supports_aliases_and_wrapped_lists(tmp_path):
    dataset_path = tmp_path / "gold.json"
    dataset_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "question": "Q1",
                        "reference": "R1",
                        "reference_contexts": ["ctx"],
                    }
                ]
            }
        )
    )

    samples = EvaluationPipeline(str(dataset_path))._load_samples(10)

    assert samples == [
        {
            "query": "Q1",
            "reference": "R1",
            "reference_contexts": ["ctx"],
            "metadata": {},
        }
    ]


def test_empty_dataset_is_rejected(tmp_path):
    dataset_path = tmp_path / "gold.json"
    dataset_path.write_text("[]")

    with pytest.raises(ValueError):
        EvaluationPipeline(str(dataset_path)).evaluate(_FakeRAG())


def test_ragas_result_normalisation_handles_metric_aliases():
    class _Result:
        def to_pandas(self):
            return pd.DataFrame(
                [
                    {
                        "context_precision": 0.5,
                        "context_recall": 0.6,
                        "faithfulness": 0.7,
                        "answer_relevancy": 0.8,
                    }
                ]
            )

    scores = EvaluationPipeline._scores_from_ragas_result(_Result())

    assert scores == {
        "context_precision": 0.5,
        "context_recall": 0.6,
        "faithfulness": 0.7,
        "answer_relevancy": 0.8,
        "answer_relevance": 0.8,
    }


def test_ragas_adapters_wrap_existing_llm_and_embeddings():
    from langchain_core.prompt_values import StringPromptValue

    rag = _FakeRAG()
    llm = EvaluationPipeline._build_ragas_llm(rag)
    embeddings = EvaluationPipeline._build_ragas_embeddings(rag)

    result = llm.generate_text(
        StringPromptValue(text="hello"), temperature=0.0
    )
    assert result.generations[0][0].text == "fake answer"
    assert embeddings.embed_text("hello") == [0.1, 0.2]


def test_json_extraction_from_fenced_llm_output():
    text = '```json\n{"answer": "ok"}\n```'

    assert EvaluationPipeline._extract_json_text(text) == '{"answer": "ok"}'
