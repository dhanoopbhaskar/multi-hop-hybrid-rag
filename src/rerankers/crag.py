"""
Corrective RAG (CRAG) implementation with:
- Cross-encoder reranking
- Relevance grader LLM
- Query rewriting and fallback mechanisms
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
import re

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9&.\-]{1,}\b")
_ENTITY_STOPWORDS = {
    "what", "which", "among", "compare", "how", "the", "was", "were",
    "did", "does", "for", "in", "its", "most", "recent", "list", "across",
    "when", "where", "who", "why", "is", "are", "and", "or", "of", "to",
    "a", "an", "on", "by", "with", "from", "between", "than", "that",
}


def _heading_boost(query: str, heading: str) -> float:
    """Reward chunks whose section heading matches the question intent."""
    if not heading:
        return 0.0

    query_lower = (query or "").lower()
    heading_lower = heading.lower()
    boost = 0.15 * _lexical_overlap_score(query, heading)

    financial_terms = (
        "revenue", "sales", "income", "expense", "r&d",
        "research and development", "profit", "margin", "earnings",
        "cash flow", "capex", "operating",
    )
    if (
        any(term in query_lower for term in financial_terms)
        and "financial highlights" in heading_lower
    ):
        boost += 0.2

    if "objective" in query_lower and "objective" in heading_lower:
        boost += 0.2

    return boost


def _lexical_overlap_score(query: str, text: str) -> float:
    """Cheap query/text lexical coverage used by the reranker fallback.

    Entity and long-number matches are weighted separately so that a chunk
    about Microsoft cannot outrank Apple's own fact chunk for an Apple query,
    and a PMID/RFC number match is not diluted by common words.
    """
    query_tokens = _TOKEN_RE.findall((query or "").lower())
    text_tokens = _TOKEN_RE.findall((text or "").lower())
    if not query_tokens or not text_tokens:
        return 0.0

    text_lower = (text or "").lower()
    query_terms = set(query_tokens)
    coverage = len(query_terms & set(text_tokens)) / len(query_terms)

    query_bigrams = set(zip(query_tokens, query_tokens[1:]))
    text_bigrams = set(zip(text_tokens, text_tokens[1:]))
    bigram_coverage = (
        len(query_bigrams & text_bigrams) / len(query_bigrams)
        if query_bigrams
        else 0.0
    )

    components = [(coverage, 0.35), (bigram_coverage, 0.15)]

    entities = {
        entity
        for entity in _ENTITY_RE.findall(query or "")
        if entity.lower() not in _ENTITY_STOPWORDS
    }
    if entities:
        matched = sum(
            1 for entity in entities if entity.lower() in text_lower
        )
        components.append((matched / len(entities), 0.30))

    numbers = {
        token
        for token in query_tokens
        if token.isdigit() and len(token) >= 4
    }
    if numbers:
        matched_numbers = sum(
            1 for number in numbers if number in text_lower
        )
        components.append((matched_numbers / len(numbers), 0.20))

    total_weight = sum(weight for _, weight in components)
    return sum(value * weight for value, weight in components) / total_weight


class RetrievalStatus(Enum):
    """Status of retrieved context."""
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"
    PARTIAL = "partial"
    UNCERTAIN = "uncertain"


@dataclass
class RerankedResult:
    """A reranked retrieval result."""
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


@dataclass
class RelevanceJudgment:
    """Judgment on context relevance."""
    is_relevant: bool
    confidence: float
    reason: str
    score: float


class CRAGPipeline:
    """
    Corrective RAG pipeline that:
    1. Reranks initial retrieval results
    2. Grades relevance of top results
    3. Triggers corrective actions (query rewrite, web search) when needed
    """
    
    RERANKER_PROMPT = """
    You are a relevance grader for a RAG system.
    Given a query and context, determine if the context is relevant.
    
    Query: {query}
    
    Context: {context}
    
    Return JSON:
    {{
        "is_relevant": true/false,
        "confidence": 0.0-1.0,
        "reason": "explanation of why or why not",
        "score": 0.0-1.0 (semantic similarity)
    }}
    """
    
    QUERY_REWRITE_PROMPT = """
    The retrieved context was not fully relevant.
    Rewrite the query to be more specific and include key entities.
    
    Original Query: {query}
    
    Return only the rewritten query:
    """
    
    def __init__(self, llm_client, reranker_model: str = "BAAI/bge-reranker-large"):
        self.llm_client = llm_client
        self.reranker_model = reranker_model
        self._load_reranker()
    
    def _load_reranker(self):
        """Load the cross-encoder reranker model."""
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.reranker_model)
            logger.info(f"Loaded reranker model: {self.reranker_model}")
        except Exception as e:
            logger.warning(f"Could not load reranker: {e}. Using fallback.")
            self.reranker = None
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[RerankedResult]:
        """
        Rerank retrieval results using cross-encoder.
        
        Args:
            query: The original search query
            results: Initial retrieval results
            top_k: Number of top results to return
        """
        if not results:
            return []
        
        if self.reranker:
            # Use cross-encoder for re-ranking
            pairs = [(query, r.get("text", "")) for r in results]
            scores = self.reranker.predict(pairs)
            
            reranked = []
            for result, score in zip(results, scores):
                reranked.append(RerankedResult(
                    id=result.get("id", ""),
                    text=result.get("text", ""),
                    score=float(score),
                    metadata=result.get("metadata", {})
                ))
            
            # Sort by score descending
            reranked.sort(key=lambda x: x.score, reverse=True)
            return reranked[:top_k]
        else:
            # Fallback: combine the retriever score with lexical coverage. A
            # flat +0.1 bonus (the previous behaviour) let chunks that merely
            # contained one common word outrank the chunk with the answer.
            reranked = []
            for result in results:
                base_score = min(
                    1.0, max(0.0, float(result.get("score", 0.0)))
                )
                lexical = _lexical_overlap_score(
                    query, result.get("text", "")
                )
                heading = (result.get("metadata") or {}).get("heading", "")
                reranked.append(RerankedResult(
                    id=result.get("id", ""),
                    text=result.get("text", ""),
                    score=(
                        0.3 * base_score
                        + 0.7 * lexical
                        + _heading_boost(query, heading)
                    ),
                    metadata=result.get("metadata", {})
                ))
            
            reranked.sort(key=lambda x: x.score, reverse=True)
            return reranked[:top_k]
    
    def grade_relevance(
        self,
        query: str,
        context: str,
        threshold: float = 0.5
    ) -> RelevanceJudgment:
        """
        Grade the relevance of a context chunk using LLM.
        
        Args:
            query: The search query
            context: The retrieved context
            threshold: Score threshold for relevance
        """
        prompt = self.RERANKER_PROMPT.format(query=query, context=context)
        
        try:
            response = self.llm_client.generate(prompt, temperature=0.0)
            
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            
            judgment = RelevanceJudgment(
                is_relevant=data.get("is_relevant", False),
                confidence=data.get("confidence", 0.5),
                reason=data.get("reason", ""),
                score=data.get("score", 0.5)
            )
            
            return judgment
        except Exception as e:
            logger.warning(f"Could not grade relevance: {e}")
            # Fallback to simple string matching
            has_overlap = bool(set(query.lower().split()) & set(context.lower().split()))
            return RelevanceJudgment(
                is_relevant=has_overlap,
                confidence=0.5,
                reason="String overlap heuristic",
                score=0.5 + (0.3 if has_overlap else -0.3)
            )
    
    def should_proceed(
        self,
        query: str,
        results: List[RerankedResult],
        top_k: int = 3,
        min_relevance_threshold: float = 0.3
    ) -> Tuple[bool, List[RerankedResult], Optional[str]]:
        """Decide whether the results are good enough or we need corrective action.

        The default threshold is calibrated for the lexical fallback reranker
        (0.4 * retrieval score + 0.6 * lexical coverage). A higher threshold
        made almost every query rewrite, which then displaced good results.

        Returns:
            Tuple of (should_proceed, top_results, corrective_action)
            corrective_action is a rewritten query if action is needed
        """
        if not results:
            return False, [], self.query_rewrite(query, "No results returned")
        
        # Check top-k results
        top_results = results[:top_k]
        
        # Count relevant results
        relevant_count = sum(1 for r in top_results if r.score >= min_relevance_threshold)
        
        # If most top results are relevant, proceed
        if relevant_count >= top_k * 0.7:
            return True, top_results, None
        
        # Check if we need query rewriting
        average_score = sum(r.score for r in top_results) / len(top_results)
        
        if average_score < min_relevance_threshold:
            # Try query rewriting
            rewritten = self.query_rewrite(query, "Low average relevance score")
            return False, top_results, rewritten
        
        # Partial results - proceed with caution
        return True, top_results, None
    
    def query_rewrite(
        self,
        original_query: str,
        reason: str,
        max_tokens: int = 100
    ) -> str:
        """Rewrite a query to improve retrieval."""
        prompt = self.QUERY_REWRITE_PROMPT.format(query=original_query)
        
        try:
            rewritten = self.llm_client.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=0.0
            )
            return rewritten.strip()
        except Exception as e:
            logger.warning(f"Query rewrite failed: {e}")
            return original_query


class NLIHallucinationChecker:
    """
    Checks for hallucinations using Natural Language Inference.
    Verifies that generated claims are supported by the context.
    """
    
    HALLUCINATION_PROMPT = """
    You are a fact-checker. Given a claim and source documents, 
    determine if the claim is supported by the documents.
    
    Claim: {claim}
    
    Sources: {sources}
    
    Return JSON:
    {{
        "is_supported": true/false,
        "confidence": 0.0-1.0,
        "evidence": "quote from source if supported"
    }}
    """
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    def check_claim(
        self,
        claim: str,
        sources: List[str]
    ) -> Tuple[bool, float, str]:
        """
        Check if a claim is supported by sources.
        
        Returns:
            Tuple of (is_supported, confidence, evidence)
        """
        sources_text = "\n---\n".join(sources[:5])  # Limit to top 5 sources
        
        prompt = self.HALLUCINATION_PROMPT.format(
            claim=claim,
            sources=sources_text
        )
        
        try:
            response = self.llm_client.generate(prompt, temperature=0.0)
            
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            
            return (
                data.get("is_supported", False),
                data.get("confidence", 0.0),
                data.get("evidence", "")
            )
        except Exception as e:
            logger.warning(f"Hallucination check failed: {e}")
            return False, 0.0, ""
    
    def check_answer(
        self,
        answer: str,
        context_chunks: List[str]
    ) -> Tuple[bool, float]:
        """
        Check all claims in an answer for hallucinations.
        Returns overall assessment.
        """
        # Simple approach: check key sentences
        sentences = answer.split(". ")
        
        supported_count = 0
        for sentence in sentences:
            is_supported, _, _ = self.check_claim(sentence, context_chunks)
            if is_supported:
                supported_count += 1
        
        if not sentences:
            return True, 1.0
        
        return supported_count == len(sentences), supported_count / len(sentences)