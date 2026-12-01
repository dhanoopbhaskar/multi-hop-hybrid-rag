"""
Agentic Query Router & Decomposer for multi-hop queries.
Classifies query complexity, decomposes into sub-queries,
and routes to appropriate tools (Vector, Graph, SQL/Table).
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re
import logging

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of queries."""
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    COMPARATIVE = "comparative"
    TEMPORAL = "temporal"
    AGGREGATION = "aggregation"
    HYBRID = "hybrid"


class SubQueryType(Enum):
    """Types of sub-queries."""
    VECTOR_SEARCH = "vector_search"
    GRAPH_TRAVERSAL = "graph_traversal"
    TABLE_QUERY = "table_query"
    SQL_QUERY = "sql_query"


@dataclass
class SubQuery:
    """A decomposed sub-query."""
    id: str
    question: str
    query_type: SubQueryType
    required_entities: List[str]
    temporal_scope: Optional[Tuple[str, str]] = None  # (start_date, end_date)
    company_filter: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecomposedQuery:
    """A fully decomposed multi-hop query."""
    original_query: str
    query_type: QueryType
    complexity: int  # 1-10 scale
    sub_queries: List[SubQuery]
    reasoning: str


class QueryRouterAgent:
    """
    LangGraph/LlamaIndex agent that:
    1. Classifies query complexity
    2. Identifies required data sources
    3. Decomposes into executable sub-queries
    """
    
    CLASSIFY_PROMPT = """
    Classify the complexity and type of the following query.
    
    Query: {query}
    
    Determine:
    1. Query type (single_hop, multi_hop, comparative, temporal, aggregation, hybrid)
    2. Complexity level (1-10)
    3. Required data sources (vector, graph, table, sql)
    4. Key entities to extract
    
    Return JSON:
    {{
        "query_type": "...",
        "complexity": 1-10,
        "data_sources": ["...", ...],
        "key_entities": ["...", ...]
    }}
    """
    
    DECOMPOSE_PROMPT = """
    Decompose the following query into sub-queries that can be answered separately.
    
    Original Query: {query}
    
    For each sub-query, specify:
    - The exact question
    - The data source needed (vector or graph)
    - Any filters or scope limitations

    The running system supports hybrid vector search and knowledge-graph
    traversal. SQL and table stores are not available, so numeric or tabular
    questions must use ``vector_search`` (the tables are indexed as text).

    Return JSON:
    {{
        "sub_queries": [
            {{
                "question": "...",
                "type": "vector_search|graph_traversal",
                "filters": {{...}}
            }}
        ]
    }}
    """
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for quick analysis."""
        self.comparison_pattern = re.compile(
            r'\b(versus|compared to|vs\.?|and|vs\b)',
            re.IGNORECASE
        )
        self.temporal_pattern = re.compile(
            r'\b(20\d{2}|20\d{2}s|Q[1-4]\s*20\d{2}|fiscal year|FY|year over year)\b',
            re.IGNORECASE
        )
        self.multihop_indicators = [
            "how did", "change", "difference", "trend", "evolution",
            "compared", "vs", "versus", "between", "across", "over time"
        ]
    
    def classify_query(self, query: str) -> DecomposedQuery:
        """
        Classify and decompose a query.
        Uses both LLM reasoning and pattern matching for speed.
        """
        # Quick analysis with patterns
        has_comparison = bool(self.comparison_pattern.search(query))
        has_temporal = bool(self.temporal_pattern.search(query))
        has_multihop = any(ind in query.lower() for ind in self.multihop_indicators)
        
        complexity = 1
        if has_comparison:
            complexity += 3
        if has_temporal:
            complexity += 2
        if has_multihop:
            complexity += 2
        
        # Determine query type
        if has_comparison and has_temporal:
            query_type = QueryType.MULTI_HOP
            complexity = min(complexity, 10)
        elif has_comparison:
            query_type = QueryType.COMPARATIVE
            complexity = min(complexity, 10)
        elif has_temporal:
            query_type = QueryType.TEMPORAL
            complexity = min(complexity + 1, 10)
        elif has_multihop:
            query_type = QueryType.MULTI_HOP
            complexity = min(complexity, 10)
        else:
            query_type = QueryType.SINGLE_HOP
        
        # Use LLM for detailed decomposition
        sub_queries = self._decompose_llm(query, query_type)
        
        reasoning = f"Detected {'comparison' if has_comparison else ''} "
        reasoning += f"{'temporal' if has_temporal else ''} "
        reasoning += f"{'multi-hop' if has_multihop else ''} elements"
        
        return DecomposedQuery(
            original_query=query,
            query_type=query_type,
            complexity=complexity,
            sub_queries=sub_queries,
            reasoning=reasoning
        )
    
    def _decompose_llm(self, query: str, query_type: QueryType) -> List[SubQuery]:
        """Use LLM to decompose the query into sub-queries."""
        prompt = self.DECOMPOSE_PROMPT.format(query=query)
        
        try:
            response = self.llm_client.generate(prompt, temperature=0.0)
            
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            
            sub_queries = []
            for i, sq_data in enumerate(data.get("sub_queries", [])):
                sub_queries.append(SubQuery(
                    id=f"sq_{i+1}",
                    question=sq_data["question"],
                    query_type=self._parse_query_type(sq_data.get("type", "vector_search")),
                    required_entities=self._extract_entities(sq_data["question"]),
                    company_filter=self._extract_companies(sq_data["question"]),
                    temporal_scope=self._extract_temporal_scope(sq_data["question"]),
                    metadata=sq_data.get("filters", {})
                ))
            
            return sub_queries
        except Exception as e:
            logger.warning(f"LLM decomposition failed: {e}")
            # Fallback to simple decomposition
            return self._fallback_decomposition(query, query_type)
    
    def _parse_query_type(self, type_str: str) -> SubQueryType:
        """Parse query type string to enum."""
        type_map = {
            "vector_search": SubQueryType.VECTOR_SEARCH,
            "graph_traversal": SubQueryType.GRAPH_TRAVERSAL,
            "table_query": SubQueryType.TABLE_QUERY,
            "sql_query": SubQueryType.SQL_QUERY,
        }
        return type_map.get(type_str, SubQueryType.VECTOR_SEARCH)
    
    def _extract_entities(self, text: str) -> List[str]:
        """Extract key entities from text using patterns."""
        entities = []
        
        # Extract company names (common patterns)
        company_pattern = re.compile(
            r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\s+(Inc\.|Corp\.|LLC|Ltd\.|Co\.|Company)\b'
        )
        entities.extend([m.group(0) for m in company_pattern.finditer(text)])
        
        # Extract tickers (uppercase 1-5 chars followed by . or end of word)
        ticker_pattern = re.compile(r'\b([A-Z]{1,5})(?:$|\s|[.,;])')
        tickers = [m.group(1) for m in ticker_pattern.finditer(text)]
        entities.extend([t for t in tickers if len(t) >= 1 and t.isupper()])
        
        return list(set(entities))
    
    def _extract_companies(self, text: str) -> Optional[List[str]]:
        """Extract company names for filtering."""
        return self._extract_entities(text) if self._extract_entities(text) else None
    
    def _extract_temporal_scope(self, text: str) -> Optional[Tuple[str, str]]:
        """Extract temporal scope from text."""
        years = re.findall(r'20\d{2}', text)
        if len(years) >= 2:
            return (years[0], years[-1])
        elif len(years) == 1:
            return (years[0], years[0])
        return None
    
    def _fallback_decomposition(
        self, 
        query: str, 
        query_type: QueryType
    ) -> List[SubQuery]:
        """Fallback when LLM fails."""
        entities = self._extract_entities(query)
        
        if query_type == QueryType.SINGLE_HOP:
            return [SubQuery(
                id="sq_1",
                question=query,
                query_type=SubQueryType.VECTOR_SEARCH,
                required_entities=entities,
                company_filter=entities,
            )]
        
        elif query_type == QueryType.MULTI_HOP:
            # Split on comparison words
            parts = re.split(r'\s*(?:versus|compared to|vs\.?|and|vs)\s*', query, flags=re.IGNORECASE)
            parts = [p.strip() for p in parts if p.strip()]
            
            sub_queries = []
            for i, part in enumerate(parts):
                sub_queries.append(SubQuery(
                    id=f"sq_{i+1}",
                    question=part,
                    query_type=SubQueryType.VECTOR_SEARCH,
                    required_entities=self._extract_entities(part),
                    company_filter=self._extract_entities(part),
                ))
            
            return sub_queries
        
        else:
            return [SubQuery(
                id="sq_1",
                question=query,
                query_type=SubQueryType.VECTOR_SEARCH,
                required_entities=entities,
            )]


class QueryExecutionAgent:
    """
    Agent that executes decomposed queries against appropriate data sources.
    Coordinates Vector Store, Knowledge Graph, and Table/CSV queries.
    """
    
    def __init__(
        self,
        vector_store,
        neo4j_driver,
        llm_client,
        embedding_model
    ):
        self.vector_store = vector_store
        self.neo4j_driver = neo4j_driver
        self.llm_client = llm_client
        self.embedding_model = embedding_model
    
    def execute_sub_query(self, sub_query: SubQuery) -> List[Dict[str, Any]]:
        """Execute a single sub-query against the appropriate data source."""
        
        if sub_query.query_type == SubQueryType.VECTOR_SEARCH:
            return self._execute_vector_query(sub_query)
        elif sub_query.query_type == SubQueryType.GRAPH_TRAVERSAL:
            return self._execute_graph_query(sub_query)
        elif sub_query.query_type == SubQueryType.TABLE_QUERY:
            return self._execute_table_query(sub_query)
        else:
            return []
    
    def _execute_vector_query(self, sub_query: SubQuery) -> List[Dict[str, Any]]:
        """Execute vector search query."""
        # Get dense embedding
        dense_vector = self.embedding_model.embed_query(sub_query.question)
        
        # Get sparse vector (BM25)
        sparse_vector = self.embedding_model.create_sparse_vector(sub_query.question)
        
        # Execute hybrid search
        results = self.vector_store.hybrid_search(
            query_text=sub_query.question,
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            limit=10
        )
        
        # Apply filters
        if sub_query.company_filter:
            results = self._filter_by_companies(results, sub_query.company_filter)
        
        return results
    
    def _execute_graph_query(self, sub_query: SubQuery) -> List[Dict[str, Any]]:
        """Execute graph traversal query."""
        results = []
        
        with self.neo4j_driver.session() as session:
            # Example: Find companies and their financial metrics
            cypher = """
            MATCH (c:Company)-[:HAS_METRIC]->(m:Metric)
            WHERE m.name CONTAINS $metric_name
            RETURN c.name as company, m.name as metric, m.value as value
            ORDER BY m.value DESC
            LIMIT 20
            """
            
            records = session.run(cypher, metric_name=sub_query.question)
            for record in records:
                results.append(dict(record))
        
        return results
    
    def _execute_table_query(self, sub_query: SubQuery) -> List[Dict[str, Any]]:
        """Execute table/CSV query."""
        # Placeholder for table querying logic
        # Would integrate with pandas or SQL queries
        return []
    
    def _filter_by_companies(
        self, 
        results: List[Dict[str, Any]], 
        companies: List[str]
    ) -> List[Dict[str, Any]]:
        """Filter results by company names."""
        if not companies:
            return results
        
        filtered = []
        for result in results:
            text = result.get("text", "").lower()
            if any(c.lower() in text for c in companies):
                filtered.append(result)
        
        return filtered if filtered else results