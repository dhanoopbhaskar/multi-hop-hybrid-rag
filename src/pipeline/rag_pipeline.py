"""
Main Multi-Hop Hybrid RAG Pipeline.

Orchestrates:
1. Document ingestion and parsing
2. Hybrid vector indexing
3. Knowledge graph construction
4. Agentic query routing and decomposition
5. CRAG reranking and self-correction
6. Citation-grounded generation
7. Evaluation and observability
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import asyncio
import logging
import json
import math
import uuid

from ..data_ingestion.parser import DocumentParser, SemanticChunker, ParsedChunk
from ..embeddings.vector_store import HybridVectorStore, EmbeddingModel
from ..knowledge_graph.extractor import KnowledgeGraphExtractor, Entity, Relationship
from ..agents.query_router import QueryRouterAgent, DecomposedQuery, SubQuery
from ..rerankers.crag import CRAGPipeline, RerankedResult, NLIHallucinationChecker

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Structured response from the RAG system."""
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    confidence: float = 0.0
    sub_query_results: Dict[str, List] = field(default_factory=dict)
    is_hallucination_free: bool = True
    debug_info: Dict[str, Any] = field(default_factory=dict)


class MultiHopHybridRAG:
    """
    End-to-end Multi-Hop Hybrid RAG Pipeline.
    
    Combines vector search, knowledge graph traversal, and LLM reasoning
    to answer complex multi-hop questions about financial documents.
    """
    
    def __init__(
        self,
        llm_client,
        vector_store: HybridVectorStore,
        embedding_model: EmbeddingModel,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        redis_client = None,
        langfuse_client = None
    ):
        # Core components
        self.llm_client = llm_client
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        
        # Document processing
        self.parser = DocumentParser()
        self.chunker = SemanticChunker()
        
        # KG extractor (lazy init)
        self._kg_extractor = None
        self._kg_uri = neo4j_uri
        self._kg_user = neo4j_user
        self._kg_password = neo4j_password
        
        # Agents
        self.query_router = QueryRouterAgent(llm_client)
        
        # CRAG pipeline
        self.crags = CRAGPipeline(llm_client)
        self.hallucination_checker = NLIHallucinationChecker(llm_client)
        
        # Observability
        self.redis = redis_client
        self.langfuse = langfuse_client
        
        # Cache for frequent queries
        self._query_cache = {}
    
    @property
    def kg_extractor(self) -> KnowledgeGraphExtractor:
        """Lazy initialization of KG extractor."""
        if self._kg_extractor is None:
            self._kg_extractor = KnowledgeGraphExtractor(
                llm_client=self.llm_client,
                neo4j_uri=self._kg_uri,
                neo4j_user=self._kg_user,
                neo4j_password=self._kg_password
            )
        return self._kg_extractor
    
    def ingest_document(
        self, 
        file_path: str, 
        doc_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Ingest and index a single document.
        
        Args:
            file_path: Path to PDF/Word document
            doc_id: Optional document ID (auto-generated if not provided)
        
        Returns:
            Ingestion statistics
        """
        from pathlib import Path
        
        if doc_id is None:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        
        logger.info(f"Ingesting document: {file_path} (ID: {doc_id})")
        
        # Parse document
        doc = self.parser.parse_document(Path(file_path))
        
        # Extract sections
        section_chunks = self.parser.extract_sections(doc, doc_id)
        
        # Create child chunks
        all_chunks: List[ParsedChunk] = []
        for chunk in section_chunks:
            child_chunks = self.chunker.chunk_section(chunk)
            all_chunks.extend(child_chunks)
        
        # Index chunks in vector store. Embed in one batch (the embedding
        # backend handles provider-level batching) and use deterministic IDs so
        # re-ingestion updates points instead of duplicating them.
        from ..embeddings.vector_store import VectorPoint

        points = []
        if all_chunks:
            dense_vectors = self.embedding_model.embed_documents(
                [chunk.text for chunk in all_chunks]
            )
            if len(dense_vectors) != len(all_chunks):
                raise RuntimeError(
                    "Embedding backend returned "
                    f"{len(dense_vectors)} vectors for {len(all_chunks)} chunks"
                )

            for chunk, dense_vector in zip(all_chunks, dense_vectors):
                sparse_vector = self.embedding_model.create_sparse_vector(
                    chunk.text
                )
                point = VectorPoint(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                    dense_vector=dense_vector,
                    sparse_indices=list(sparse_vector.keys()),
                    sparse_values=list(sparse_vector.values()),
                    payload=chunk.to_dict(),
                )
                points.append(point)

        self.vector_store.upsert_points(points)
        
        # Extract and load knowledge graph
        entities: List[Entity] = []
        relationships: List[Relationship] = []
        
        for chunk in section_chunks[:100]:  # Limit for speed
            ents, rels = self.kg_extractor.extract_from_chunk(chunk.text)
            entities.extend(ents)
            relationships.extend(rels)
        
        if entities:
            self.kg_extractor.load_to_neo4j(entities, relationships, [])
        
        stats = {
            "doc_id": doc_id,
            "section_chunks": len(section_chunks),
            "child_chunks": len(all_chunks),
            "entities_extracted": len(entities),
            "relationships_extracted": len(relationships),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Ingestion complete: {stats}")
        return stats
    
    def query(
        self, 
        query: str, 
        max_tokens: int = 2000,
        temperature: float = 0.1
    ) -> RAGResponse:
        """
        Execute a multi-hop query.
        
        Args:
            query: The user's question
            max_tokens: Max tokens for LLM generation
            temperature: LLM temperature
        
        Returns:
            Structured response with answer, sources, and citations
        """
        logger.info(f"Processing query: {query}")
        
        # Check cache first
        cache_key = self._get_cache_key(query)
        if cache_key and cache_key in self._query_cache:
            logger.info("Cache hit")
            return self._query_cache[cache_key]
        
        # Step 1: Decompose query
        decomposed = self.query_router.classify_query(query)
        logger.info(f"Query classified as {decomposed.query_type} with complexity {decomposed.complexity}")
        
        # Step 2: Execute sub-queries
        sub_query_results = {}
        all_sources = []
        
        for sub_query in decomposed.sub_queries:
            logger.info(f"Executing sub-query: {sub_query.question}")
            results = self._execute_sub_query_with_cache(sub_query)
            sub_query_results[sub_query.id] = results
            all_sources.extend(results)
        
        # Step 3: Rerank and self-correct
        top_sources: List[Dict[str, Any]] = []
        if all_sources:
            query_batches = [
                (sub_query.question, sub_query_results[sub_query.id])
                for sub_query in decomposed.sub_queries
            ]
            reranked = self._balanced_rerank(query_batches)

            # Check if we need corrective action
            should_proceed, _, rewritten_query = self.crags.should_proceed(
                query, reranked
            )

            if not should_proceed and rewritten_query:
                logger.info(f"Rewrite triggered: {rewritten_query}")
                # Execute rewritten query
                rw_decomposed = self.query_router.classify_query(rewritten_query)
                for sq in rw_decomposed.sub_queries:
                    results = self._execute_sub_query_with_cache(sq)
                    sub_query_results[f"rewrite_{sq.id}"] = results
                    all_sources.extend(results)
                    query_batches.append(
                        (sq.question, sub_query_results[f"rewrite_{sq.id}"])
                    )

                if query_batches:
                    reranked = self._balanced_rerank(query_batches)

            top_sources = self._reranked_to_sources(reranked, all_sources)

        # Step 4: Generate answer with citations
        answer = self._generate_answer(
            query=query,
            context=top_sources,
            max_tokens=max_tokens,
            temperature=temperature,
            sub_query_results=sub_query_results
        )
        
        # Step 5: Verify for hallucinations
        is_valid, confidence = self.hallucination_checker.check_answer(
            answer=answer.answer,
            context_chunks=[s.get("text", "") for s in top_sources]
        )
        
        # Step 6: Build response
        response = RAGResponse(
            answer=answer.answer,
            sources=top_sources,
            citations=self._extract_citations(answer.answer),
            confidence=confidence,
            sub_query_results=sub_query_results,
            is_hallucination_free=is_valid,
            debug_info={
                "query_type": decomposed.query_type.value,
                "complexity": decomposed.complexity,
                "sub_query_count": len(decomposed.sub_queries),
                "source_count": len(all_sources),
                "hallucination_check": is_valid
            }
        )
        
        # Cache result
        if cache_key:
            self._query_cache[cache_key] = response
        
        # Log to observability
        self._log_query(query, response)
        
        return response
    
    def _balanced_rerank(
        self,
        query_batches: List[Tuple[str, List[Dict[str, Any]]]],
        max_total: int = 10,
    ) -> List[RerankedResult]:
        """Rerank each sub-query separately, then round-robin the results.

        A single rerank over the concatenated result set lets one company or
        document dominate the context.  Keeping a small quota per sub-query
        preserves evidence for every hop of a multi-hop question.
        """
        batches = [(question, results) for question, results in query_batches if results]
        if not batches:
            return []

        per_batch = max(2, max_total // len(batches))
        ranked_batches = [
            self.crags.rerank(question, results, top_k=per_batch)
            for question, results in batches
        ]

        balanced: List[RerankedResult] = []
        seen = set()
        for rank in range(per_batch):
            for ranked in ranked_batches:
                if rank >= len(ranked):
                    continue
                item = ranked[rank]
                key = (
                    str(item.id)
                    if item.id not in (None, "")
                    else item.text[:120]
                )
                if key in seen:
                    continue
                seen.add(key)
                balanced.append(item)
        return balanced[:max_total]

    @staticmethod
    def _reranked_to_sources(
        reranked: List[RerankedResult],
        sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Convert reranked results back to source dicts for generation/eval."""
        by_id = {
            str(source.get("id")): source
            for source in sources
            if source.get("id") is not None
        }

        converted: List[Dict[str, Any]] = []
        for result in reranked:
            base = dict(by_id.get(str(result.id), {}))
            base.update(
                {
                    "id": result.id,
                    "text": result.text or base.get("text", ""),
                    "score": result.score,
                    "metadata": result.metadata or base.get("metadata", {}),
                }
            )
            converted.append(base)
        return converted

    def _execute_sub_query_with_cache(
        self, 
        sub_query: SubQuery
    ) -> List[Dict[str, Any]]:
        """Execute sub-query with Redis caching."""
        cache_key = f"subq:{sub_query.question}"
        
        if self.redis:
            cached = self.redis.get(cache_key)
            if cached:
                return json.loads(cached)
        
        results = self._execute_sub_query(sub_query)
        
        if self.redis:
            self.redis.setex(cache_key, 300, json.dumps(results))  # 5 min TTL
        
        return results
    
    def _execute_sub_query(self, sub_query: SubQuery) -> List[Dict[str, Any]]:
        """Execute sub-query against the best available data source.

        Only vector search and graph traversal are backed by real stores in
        this project. SQL/table sub-queries (and graph queries when the graph
        is empty) fall back to hybrid vector search instead of returning
        nothing.
        """
        if sub_query.query_type.value == "graph_traversal":
            try:
                with self.kg_extractor.neo4j_driver.session() as session:
                    cypher = """
                    MATCH (c:Company)-[:HAS_METRIC]->(m:Metric)
                    RETURN c.name as company, m.name as metric, m.value as value
                    LIMIT 20
                    """
                    records = session.run(cypher)
                    graph_results = [dict(r) for r in records]
                if graph_results:
                    return graph_results
                logger.info(
                    "Graph traversal returned no rows; falling back to "
                    "vector search"
                )
            except Exception:
                logger.warning(
                    "Graph traversal failed; falling back to vector search",
                    exc_info=True,
                )

        dense_vector = self.embedding_model.embed_query(sub_query.question)
        sparse_vector = self.embedding_model.create_sparse_vector(
            sub_query.question
        )
        return self.vector_store.hybrid_search(
            query_text=sub_query.question,
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            limit=30
        )
    
    def _generate_answer(
        self,
        query: str,
        context: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        sub_query_results: Dict[str, List]
    ) -> RAGResponse:
        """Generate answer with proper citations."""
        
        # Format context with citations
        context_text = "\n\n".join([
            f"[{i+1}] {c.get('text', '')[:1200]}..."
            for i, c in enumerate(context[:10])
        ])
        
        prompt = f"""
        You are a financial analyst answering a multi-hop query about SEC 10-K filings.
        
        Query: {query}
        
        Relevant Context:
        {context_text}
        
        Requirements:
        1. Answer the query comprehensively
        2. Cite all facts using [N] format where N is the source number above
        3. If any information is not in the context, say "not disclosed in the filings"
        4. Be precise about dates, figures, and comparisons
        
        Return JSON:
        {{
            "answer": "your comprehensive answer",
            "citations": [[1, 2, 3], ...]
        }}
        """
        
        response = self.llm_client.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        try:
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            return RAGResponse(
                answer=data.get("answer", response),
                citations=data.get("citations", [])
            )
        except ValueError:
            return RAGResponse(answer=response)
    
    def _extract_citations(self, text: str) -> List[str]:
        """Extract citations from generated answer."""
        import re
        return re.findall(r'\[\d+\]', text)
    
    def _get_cache_key(self, query: str) -> Optional[str]:
        """Get the in-process cache key for a query."""
        return f"query:{hash(query)}"
    
    def _log_query(self, query: str, response: RAGResponse) -> None:
        """Log query for observability."""
        if self.langfuse:
            try:
                self.langfuse.create_event(
                    name="rag-query",
                    input={"query": query},
                    output=response.model_dump() if hasattr(response, "model_dump") else str(response),
                    metadata={"timestamp": datetime.now().isoformat()},
                )
            except Exception:
                # Observability must never break query handling.
                logger.warning("Failed to log query to Langfuse", exc_info=True)


# Additional utility classes

@dataclass
class EvaluationMetrics:
    """RAG evaluation metrics."""
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    hallucination_rate: float


class EvaluationPipeline:
    """
    CI/CD evaluation pipeline for RAG systems.

    Runs the RAG system over a golden dataset and scores the resulting answers
    with Ragas (default) or DeepEval. No metrics are hardcoded: every score is
    derived from the dataset, retrieved contexts and generated answer.
    """

    def __init__(
        self,
        gold_dataset_path: str,
        *,
        backend: str = "ragas",
        llm=None,
        embeddings=None,
        raise_exceptions: bool = False,
        show_progress: bool = False,
    ):
        self.gold_dataset_path = gold_dataset_path
        self.backend = backend.lower()
        if self.backend not in {"ragas", "deepeval"}:
            raise ValueError(
                "Evaluation backend must be 'ragas' or 'deepeval', "
                f"got {backend!r}"
            )
        self.llm = llm
        self.embeddings = embeddings
        self.raise_exceptions = raise_exceptions
        self.show_progress = show_progress
        self.metrics_history: List[Dict[str, Any]] = []

    def evaluate(
        self,
        rag_system: MultiHopHybridRAG,
        sample_size: int = 100,
    ) -> EvaluationMetrics:
        """Run the RAG system on the golden dataset and compute real metrics."""
        samples = self._load_samples(sample_size)
        if not samples:
            raise ValueError(
                f"No evaluable samples found in {self.gold_dataset_path!r}"
            )

        rows: List[Dict[str, Any]] = []
        for sample in samples:
            response = rag_system.query(sample["query"])
            contexts = [
                source.get("text", "")
                for source in (response.sources or [])
                if source.get("text")
            ]
            rows.append(
                {
                    "query": sample["query"],
                    "reference": sample["reference"],
                    "contexts": contexts,
                    "answer": response.answer,
                    "metadata": sample["metadata"],
                }
            )

        scores = self._compute_scores(rows, rag_system)
        faithfulness = self._as_float(scores.get("faithfulness"))
        hallucination_rate = (
            max(0.0, min(1.0, 1.0 - faithfulness))
            if not math.isnan(faithfulness)
            else math.nan
        )

        metrics = EvaluationMetrics(
            context_precision=self._as_float(
                scores.get("context_precision")
            ),
            context_recall=self._as_float(scores.get("context_recall")),
            faithfulness=faithfulness,
            answer_relevance=self._as_float(
                scores.get("answer_relevance", scores.get("answer_relevancy"))
            ),
            hallucination_rate=hallucination_rate,
        )

        self.metrics_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "dataset": self.gold_dataset_path,
                "backend": self.backend,
                "num_samples": len(rows),
                "metrics": vars(metrics),
                "samples": [
                    {
                        "query": row["query"],
                        "answer": row["answer"],
                        "num_contexts": len(row["contexts"]),
                    }
                    for row in rows
                ],
            }
        )

        return metrics

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------
    def _load_samples(self, sample_size: int) -> List[Dict[str, Any]]:
        from pathlib import Path

        path = Path(self.gold_dataset_path)
        with path.open() as handle:
            payload = json.load(handle)

        if isinstance(payload, dict):
            for key in ("samples", "data", "examples", "questions"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(
                "Golden dataset must be a JSON list (or an object containing "
                "a 'samples'/'data' list)."
            )

        if sample_size is not None and sample_size > 0:
            payload = payload[:sample_size]

        samples: List[Dict[str, Any]] = []
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                logger.warning("Skipping dataset row %s: not an object", index)
                continue

            query = (
                item.get("query")
                or item.get("question")
                or item.get("user_input")
                or item.get("input")
            )
            reference = (
                item.get("ground_truth")
                or item.get("reference")
                or item.get("answer")
                or item.get("expected_output")
            )
            if not query or reference is None:
                logger.warning(
                    "Skipping dataset row %s: missing query or ground truth",
                    index,
                )
                continue

            reference_contexts = (
                item.get("reference_contexts")
                or item.get("contexts")
                or item.get("ground_truth_contexts")
                or []
            )
            if isinstance(reference_contexts, str):
                reference_contexts = [reference_contexts]

            samples.append(
                {
                    "query": str(query),
                    "reference": str(reference),
                    "reference_contexts": list(reference_contexts),
                    "metadata": item.get("metadata", {}),
                }
            )

        return samples

    # ------------------------------------------------------------------
    # Backend dispatch
    # ------------------------------------------------------------------
    def _compute_scores(
        self,
        rows: List[Dict[str, Any]],
        rag_system: MultiHopHybridRAG,
    ) -> Dict[str, float]:
        if self.backend == "ragas":
            return self._evaluate_with_ragas(rows, rag_system)
        return self._evaluate_with_deepeval(rows, rag_system)

    def _evaluate_with_ragas(
        self,
        rows: List[Dict[str, Any]],
        rag_system: MultiHopHybridRAG,
    ) -> Dict[str, float]:
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from ragas import EvaluationDataset, SingleTurnSample, evaluate
                from ragas.metrics import (
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    faithfulness,
                )
        except ImportError as exc:
            raise RuntimeError(
                "Ragas evaluation requested but ragas is not installed. "
                "Install it with `pip install ragas` or use "
                "EvaluationPipeline(..., backend='deepeval')."
            ) from exc

        samples = [
            SingleTurnSample(
                user_input=row["query"],
                retrieved_contexts=row["contexts"],
                response=row["answer"],
                reference=row["reference"],
            )
            for row in rows
        ]
        dataset = EvaluationDataset(samples=samples)

        metrics = [faithfulness, answer_relevancy]
        # Reference-based metrics need a ground-truth answer.
        if all(row["reference"] for row in rows):
            metrics.extend([context_precision, context_recall])

        result = evaluate(
            dataset,
            metrics=metrics,
            llm=self.llm or self._build_ragas_llm(rag_system),
            embeddings=self.embeddings
            or self._build_ragas_embeddings(rag_system),
            raise_exceptions=self.raise_exceptions,
            show_progress=self.show_progress,
        )

        return self._scores_from_ragas_result(result)

    def _evaluate_with_deepeval(
        self,
        rows: List[Dict[str, Any]],
        rag_system: MultiHopHybridRAG,
    ) -> Dict[str, float]:
        try:
            from deepeval.metrics import (
                AnswerRelevancyMetric,
                ContextualPrecisionMetric,
                ContextualRecallMetric,
                FaithfulnessMetric,
            )
            from deepeval.models import DeepEvalBaseLLM
            from deepeval.test_case import LLMTestCase
        except ImportError as exc:
            raise RuntimeError(
                "DeepEval evaluation requested but deepeval is not installed. "
                "Install it with `pip install deepeval` or use backend='ragas'."
            ) from exc

        llm_client = getattr(rag_system, "llm_client", None)
        if llm_client is None:
            raise ValueError("RAG system has no llm_client to evaluate with")

        class _DeepEvalLLM(DeepEvalBaseLLM):
            def __init__(self):
                self._client = llm_client
                super().__init__(
                    model=getattr(llm_client, "model", "rag-eval-llm")
                )

            def load_model(self, *args, **kwargs):
                return self._client

            def generate(self, prompt, schema=None, **kwargs):
                text = self._client.generate(str(prompt))
                if schema is not None:
                    return schema.model_validate_json(
                        EvaluationPipeline._extract_json_text(text)
                    )
                return text

            async def a_generate(self, prompt, schema=None, **kwargs):
                return await asyncio.to_thread(
                    self.generate, prompt, schema
                )

            def get_model_name(self, *args, **kwargs):
                return getattr(
                    self._client, "model", "rag-eval-llm"
                )

        model = _DeepEvalLLM()
        metric_instances = {
            "faithfulness": FaithfulnessMetric(
                model=model, include_reason=False
            ),
            "answer_relevance": AnswerRelevancyMetric(
                model=model, include_reason=False
            ),
            "context_precision": ContextualPrecisionMetric(
                model=model, include_reason=False
            ),
            "context_recall": ContextualRecallMetric(
                model=model, include_reason=False
            ),
        }

        totals: Dict[str, List[float]] = {name: [] for name in metric_instances}
        for row in rows:
            test_case = LLMTestCase(
                input=row["query"],
                actual_output=row["answer"],
                expected_output=row["reference"],
                context=row["contexts"],
                retrieval_context=row["contexts"],
            )
            for name, metric in metric_instances.items():
                try:
                    metric.measure(test_case)
                    if metric.score is not None:
                        totals[name].append(float(metric.score))
                except Exception:
                    if self.raise_exceptions:
                        raise
                    logger.warning(
                        "DeepEval metric %s failed for query %r",
                        name,
                        row["query"],
                        exc_info=True,
                    )

        return {
            name: (
                sum(values) / len(values)
                if values
                else math.nan
            )
            for name, values in totals.items()
        }

    # ------------------------------------------------------------------
    # Adapters
    # ------------------------------------------------------------------
    @staticmethod
    def _build_ragas_llm(rag_system: MultiHopHybridRAG):
        llm_client = getattr(rag_system, "llm_client", None)
        if llm_client is None:
            raise ValueError("RAG system has no llm_client to evaluate with")

        try:
            from langchain_core.outputs import Generation, LLMResult
            from ragas.llms import BaseRagasLLM
        except ImportError as exc:  # pragma: no cover - dependency issue
            raise RuntimeError(
                "Ragas requires langchain-core for its LLM wrapper"
            ) from exc

        class _RagasLLM(BaseRagasLLM):
            def generate_text(
                self,
                prompt,
                n: int = 1,
                temperature: float = 0.01,
                stop=None,
                callbacks=None,
            ):
                prompt_text = (
                    prompt.to_string()
                    if hasattr(prompt, "to_string")
                    else str(prompt)
                )
                text = llm_client.generate(
                    prompt_text,
                    temperature=temperature,
                )
                return LLMResult(
                    generations=[
                        [Generation(text=text) for _ in range(max(1, n))]
                    ]
                )

            async def agenerate_text(
                self,
                prompt,
                n: int = 1,
                temperature: float = 0.01,
                stop=None,
                callbacks=None,
            ):
                return await asyncio.to_thread(
                    self.generate_text,
                    prompt,
                    n,
                    temperature,
                    stop,
                    callbacks,
                )

            def is_finished(self, response) -> bool:
                return True

        return _RagasLLM()

    @staticmethod
    def _build_ragas_embeddings(rag_system: MultiHopHybridRAG):
        embedding_model = getattr(rag_system, "embedding_model", None)
        if embedding_model is None:
            raise ValueError(
                "RAG system has no embedding_model for Ragas answer relevancy"
            )

        try:
            from ragas.embeddings import BaseRagasEmbedding
        except ImportError as exc:  # pragma: no cover - dependency issue
            raise RuntimeError("Ragas is not installed") from exc

        class _RagasEmbeddings(BaseRagasEmbedding):
            def embed_text(self, text: str, **kwargs) -> List[float]:
                return embedding_model.embed_query(text)

            async def aembed_text(
                self, text: str, **kwargs
            ) -> List[float]:
                return await asyncio.to_thread(
                    embedding_model.embed_query, text
                )

        return _RagasEmbeddings()

    # ------------------------------------------------------------------
    # Result normalisation
    # ------------------------------------------------------------------
    @staticmethod
    def _scores_from_ragas_result(result) -> Dict[str, float]:
        frame = result.to_pandas()
        aliases = {
            "answer_relevance": ("answer_relevance", "answer_relevancy"),
            "answer_relevancy": ("answer_relevancy", "answer_relevance"),
        }

        scores: Dict[str, float] = {}
        for name in (
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevance",
            "answer_relevancy",
        ):
            columns = aliases.get(name, (name,))
            column = next(
                (candidate for candidate in columns if candidate in frame),
                None,
            )
            if column is None:
                continue
            mean = frame[column].dropna().mean()
            if not math.isnan(float(mean)):
                scores[name] = float(mean)
        return scores

    @staticmethod
    def _as_float(value: Optional[float]) -> float:
        if value is None:
            return math.nan
        try:
            return float(value)
        except (TypeError, ValueError):
            return math.nan

    @staticmethod
    def _extract_json_text(text: str) -> str:
        """Extract a JSON object from an LLM response, tolerating fences."""
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                candidate = cleaned[start : end + 1]
                json.loads(candidate)
                return candidate
            raise

    def compare_variants(
        self,
        rag_a: MultiHopHybridRAG,
        rag_b: MultiHopHybridRAG,
        queries: List[str]
    ) -> Dict[str, Any]:
        """Compare two RAG variants."""
        comparisons = []
        
        for query in queries:
            resp_a = rag_a.query(query)
            resp_b = rag_b.query(query)
            
            comparisons.append({
                "query": query,
                "response_a": resp_a.answer,
                "response_b": resp_b.answer,
                "a_better": resp_a.confidence > resp_b.confidence
            })
        
        return {
            "comparisons": comparisons,
            "a_wins": sum(1 for c in comparisons if c["a_better"]),
            "b_wins": sum(1 for c in comparisons if not c["a_better"])
        }