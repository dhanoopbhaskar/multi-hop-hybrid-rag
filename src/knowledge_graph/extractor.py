"""
Knowledge Graph extraction for financial documents.
Extracts entities, metrics, and temporal relationships.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from logging import Logger
import logging
import re

logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents an extracted entity."""
    id: str
    name: str
    entity_type: str  # company, metric, financial_ratio, date, ticker, etc.
    confidence: float
    source_chunk: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relationship:
    """Represents a relationship between entities."""
    source_id: str
    target_id: str
    rel_type: str
    confidence: float
    source_text: str
    sentence: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalLink:
    """Represents a temporal relationship."""
    entity_id: str
    date: str
    value: Any
    source_chunk: str
    metric_name: str


class KnowledgeGraphExtractor:
    """
    Extracts entities and relationships from financial documents
    using LLM-based extraction pipeline.
    """
    
    ENTITY_PROMPT = """
    Extract all relevant entities from the following text chunk from a SEC 10-K filing.
    
    Text: {text}
    
    Identify:
    1. Company names and tickers
    2. Financial metrics (revenue, EBITDA, capex, etc.)
    3. Dates and periods (e.g., "2023", "Q3 FY2023")
    4. Risk factors and disclosures
    5. Business segments and subsidiaries
    
    Return as JSON:
    {{
        "entities": [
            {{"name": "...", "type": "...", "confidence": 0.0-1.0, "attributes": {{...}}}}
        ],
        "relationships": [
            {{"source": "...", "target": "...", "type": "...", "confidence": 0.0-1.0}}
        ]
    }}
    """
    
    TEMPORAL_PROMPT = """
    Extract all temporal financial data from this text.
    
    Text: {text}
    
    Return as JSON:
    {{
        "temporal_data": [
            {{"metric": "revenue", "date": "2023", "value": 1234567890, "unit": "USD", "company": "..."}}
        ]
    }}
    """
    
    def __init__(self, llm_client, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        self.llm_client = llm_client
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.graph_schema = self._get_schema()
        self._neo4j_driver = None

    @property
    def neo4j_driver(self):
        """Lazily create a reusable Neo4j driver for graph traversal."""
        if self._neo4j_driver is None:
            from neo4j import GraphDatabase

            self._neo4j_driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
            )
        return self._neo4j_driver

    def close(self) -> None:
        """Close the Neo4j driver, if one was opened."""
        if self._neo4j_driver is not None:
            self._neo4j_driver.close()
            self._neo4j_driver = None
    
    def _get_schema(self) -> str:
        """Return Cypher schema for the knowledge graph."""
        return """
        CREATE CONSTRAINT company_id IF NOT EXISTS FOR (c:Company) REQUIRE c.id IS UNIQUE;
        CREATE CONSTRAINT metric_id IF NOT EXISTS FOR (m:Metric) REQUIRE m.id IS UNIQUE;
        CREATE CONSTRAINT date_id IF NOT EXISTS FOR (d:Date) REQUIRE d.id IS UNIQUE;
        
        CREATE INDEX metric_name FOR (m:Metric) ON (m.name);
        CREATE INDEX company_ticker FOR (c:Company) ON (c.ticker);
        """
    
    def extract_from_chunk(self, chunk_text: str) -> Tuple[List[Entity], List[Relationship]]:
        """Extract entities and relationships from a text chunk."""
        prompt = self.ENTITY_PROMPT.format(text=chunk_text)
        
        # In production, call LLM API
        # For now, return placeholder
        response = self.llm_client.generate(prompt)
        
        entities = []
        relationships = []
        
        try:
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            
            for ent_data in data.get("entities", []):
                entity = Entity(
                    id=f"ent_{len(entities)}",
                    name=ent_data["name"],
                    entity_type=ent_data["type"],
                    confidence=ent_data.get("confidence", 0.5),
                    source_chunk=chunk_text[:200],
                    attributes=ent_data.get("attributes", {})
                )
                entities.append(entity)
            
            for rel_data in data.get("relationships", []):
                rel = Relationship(
                    source_id=rel_data["source"],
                    target_id=rel_data["target"],
                    rel_type=rel_data["type"],
                    confidence=rel_data.get("confidence", 0.5),
                    source_text=rel_data.get("source_text", ""),
                )
                relationships.append(rel)
        except json.JSONDecodeError:
            logger.warning(f"Could not parse LLM response for chunk")
        
        return entities, relationships
    
    def extract_temporal_data(self, chunk_text: str) -> List[TemporalLink]:
        """Extract temporal financial data from a chunk."""
        prompt = self.TEMPORAL_PROMPT.format(text=chunk_text)
        response = self.llm_client.generate(prompt)
        
        temporal_data = []
        
        try:
            from ..utils.json_response import parse_json_response
            data = parse_json_response(response)
            
            for td in data.get("temporal_data", []):
                link = TemporalLink(
                    entity_id=td.get("company", "unknown"),
                    date=td.get("date", "unknown"),
                    value=td.get("value"),
                    source_chunk=chunk_text[:200],
                    metric_name=td.get("metric", "unknown")
                )
                temporal_data.append(link)
        except json.JSONDecodeError:
            pass
        
        return temporal_data
    
    def load_to_neo4j(
        self,
        entities: List[Entity],
        relationships: List[Relationship],
        temporal_data: List[TemporalLink]
    ) -> None:
        """Load extracted data into Neo4j."""
        driver = self.neo4j_driver
        
        with driver.session() as session:
            # Create constraints
            session.run(self.graph_schema)
            
            # Create entity nodes
            for entity in entities:
                cypher = """
                MERGE (n {id: $id})
                SET n.name = $name,
                    n.type = $type,
                    n.confidence = $confidence,
                    n.attributes = $attributes
                """
                session.run(cypher, {
                    "id": entity.id,
                    "name": entity.name,
                    "type": entity.entity_type,
                    "confidence": entity.confidence,
                    "attributes": entity.attributes
                })
            
            # Create relationships
            for rel in relationships:
                cypher = """
                MATCH (a {id: $source_id}), (b {id: $target_id})
                MERGE (a)-[r:REL {type: $rel_type}]->(b)
                SET r.confidence = $confidence, r.source_text = $source_text
                """
                session.run(cypher, {
                    "source_id": rel.source_id,
                    "target_id": rel.target_id,
                    "rel_type": rel.rel_type,
                    "confidence": rel.confidence,
                    "source_text": rel.source_text
                })
        
        logger.info(f"Loaded {len(entities)} entities, {len(relationships)} relationships to Neo4j")