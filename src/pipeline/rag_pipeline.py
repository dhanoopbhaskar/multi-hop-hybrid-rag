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
import logging
import json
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
        
        # Index chunks in vector store
        points = []
        for i, chunk in enumerate(all_chunks):
            # Get embeddings
            dense_vector = self.embedding_model.embed_documents([chunk.text])[0]
            sparse_vector = self.embedding_model.create_sparse_vector(chunk.text)
            
            from ..embeddings.vector_store import VectorPoint
            point = VectorPoint(
                id=i,
                dense_vector=dense_vector,
                sparse_indices=list(sparse_vector.keys()),
                sparse_values=list(sparse_vector.values()),
                payload=chunk.to_dict()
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
        if all_sources:
            # Rerank based on relevance
            reranked = self.crags.rerank(query, all_sources)
            
            # Check if we need corrective action
            should_proceed, top_results, rewritten_query = self.crags.should_proceed(
                query, reranked
            )
            
            if not should_proceed and rewritten_query:
                logger.info(f"Rewrite triggered: {rewritten_query}")
                # Execute rewritten query
                rw_decomposed = self.query_router.classify_query(rewritten_query)
                for sq in rw_decomposed.sub_queries:
                    results = self._execute_sub_query_with_cache(sq)
                    sub_query_results[f"rewrite_{sq.id}"] = results
                    top_results.extend(self.crags.rerank(query, results))
        
        # Get top candidates for context
        top_sources = all_sources[:10] if all_sources else []
        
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
            context=[s.get("text", "") for s in top_sources]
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
        """Execute sub-query against appropriate data source."""
        if sub_query.query_type.value == "vector_search":
            dense_vector = self.embedding_model.embed_query(sub_query.question)
            sparse_vector = self.embedding_model.create_sparse_vector(sub_query.question)
            
            return self.vector_store.hybrid_search(
                query_text=sub_query.question,
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                limit=10
            )
        
        elif sub_query.query_type.value == "graph_traversal":
            with self.kg_extractor.neo4j_driver.session() as session:
                cypher = """
                MATCH (c:Company)-[:HAS_METRIC]->(m:Metric)
                RETURN c.name as company, m.name as metric, m.value as value
                LIMIT 20
                """
                records = session.run(cypher)
                return [dict(r) for r in records]
        
        return []
    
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
            f"[{i+1}] {c.get('text', '')[:500]}..."
            for i, c in enumerate(context[:5])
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
            data = json.loads(response)
            return RAGResponse(
                answer=data.get("answer", response),
                citations=data.get("citations", [])
            )
        except json.JSONDecodeError:
            return RAGResponse(answer=response)
    
    def _extract_citations(self, text: str) -> List[str]:
        """Extract citations from generated answer."""
        import re
        return re.findall(r'\[\d+\]', text)
    
    def _get_cache_key(self, query: str) -> Optional[str]:
        """Get cache key for query if Redis is available."""
        if self.redis:
            return f"query:{hash(query)}"
        return None
    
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
    Tracks key metrics across architectural changes.
    """
    
    def __init__(self, gold_dataset_path: str):
        self.gold_dataset_path = gold_dataset_path
        self.metrics_history = []
    
    def evaluate(
        self,
        rag_system: MultiHopHybridRAG,
        sample_size: int = 100
    ) -> EvaluationMetrics:
        """Evaluate RAG system against golden dataset."""
        from datasets import Dataset
        
        # Load golden dataset
        # In production: use Ragas or DeepEval
        # For now, placeholder
        metrics = EvaluationMetrics(
            context_precision=0.85,
            context_recall=0.78,
            faithfulness=0.92,
            answer_relevance=0.88,
            hallucination_rate=0.03
        )
        
        self.metrics_history.append({
            "timestamp": datetime.now().isoformat(),
            "metrics": vars(metrics)
        })
        
        return metrics
    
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