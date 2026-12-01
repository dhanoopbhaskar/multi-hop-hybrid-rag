# Multi-Hop Hybrid RAG System

An **Agentic Multi-Hop Hybrid RAG System with Automated Evaluation & Self-Correction** for dense, cross-referenced domains like SEC financial filings, legal contracts, or clinical guidelines.

## Overview

Standard RAG fails on complex queries because naive vector similarity misses exact terminology, ignores structural relationships across documents, and blindly trusts noisy retrieved chunks. This project solves all three in an end-to-end production architecture.

## Architecture

### Layers

| Layer | Implementation | Purpose |
|-------|---------------|---------|
| **Ingestion & Layout-Aware Parsing** | Docling/Unstructured | Parse PDFs while preserving tables and section hierarchies |
| **Dual-Index Storage** | Qdrant (Hybrid Vector) + Neo4j (Knowledge Graph) | Vector similarity + BM25 + Graph traversal |
| **Agentic Query Router & Decomposer** | LangGraph/LlamaIndex agent | Classify and decompose multi-hop questions |
| **Reranking & Self-Correction (CRAG)** | BGE-Reranker + Relevance Grader LLM | Filter noise, trigger query rewriting |
| **Citation-Grounded Generation** | Structured output with NLI Hallucination Checker | Ensure auditability, catch hallucinations |

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.10+
- OpenAI API key (or compatible LLM)

### Installation

```bash
# Clone and setup
git clone <repo-url>
cd multi-hop-hybrid-rag

# Run setup script
python scripts/setup.py
```

### Start Infrastructure

```bash
# Start all services
docker compose up -d

# Verify services are running
docker compose ps
```

### Environment Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

#### LLM Provider Selection

Choose your preferred LLM provider:

**For OpenAI:**
```bash
OPENAI_API_KEY=your_openai_api_key
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
```

**For DeepSeek:**
```bash
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
```

**For Ollama (local models):**
```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama3
```

#### Infrastructure Settings:
```bash
NEO4J_PASSWORD=your_neo4j_password
PHOENIX_API_KEY=your_phoenix_api_key  # optional
```

### Ingest Documents

```bash
python scripts/main.py ingest /path/to/10k.pdf --doc-id company_a_2024
```

### Query the System

```bash
# Simple query
python scripts/main.py query "What was Company A's revenue in 2023?"

# Multi-hop query with JSON output
python scripts/main.py query "Compare Company A's R&D spend to Company B's between 2022-2024" --format json
```

## API Usage

```python
from src.pipeline.rag_pipeline import MultiHopHybridRAG

# Initialize
rag = create_rag_system()  # From scripts.main

# Ingest documents
stats = rag.ingest_document("/path/to/filings.pdf", doc_id="company_a_10k")

# Query
response = rag.query(
    "How did supply chain risk disclosures evolve for Company A "
    "compared to Company B between 2022 and 2024?"
)

print(response.answer)
print(f"Citations: {response.citations}")
print(f"Confidence: {response.confidence}")
```

## Project Structure

```
├── configs/
│   └── settings.py          # Configuration management
├── data_ingestion/
│   ├── parser.py           # Layout-aware document parsing
│   └── chunking.py         # Semantic chunking
├── embeddings/
│   └── vector_store.py     # Hybrid vector store
├── knowledge_graph/
│   └── extractor.py        # Entity/relationship extraction
├── agents/
│   └── query_router.py     # Query classification & decomposition
├── rerankers/
│   └── crag.py            # Corrective RAG pipeline
├── pipeline/
│   └── rag_pipeline.py    # Main orchestration
├── scripts/
│   ├── main.py            # Entry point
│   ├── setup.py           # Setup utility
│   └── evaluate.py        # Evaluation pipeline
├── docker-compose.yml     # Infrastructure services
└── pyproject.toml         # Python dependencies
```

## Key Features

### 1. Semantic & Parent-Child Chunking
- Child chunks: 256 tokens for precision
- Parent sections: 1024+ tokens for context
- Preserves section hierarchies

### 2. Hybrid Vector Search
- Dense embeddings for semantic similarity
- Sparse BM25/SPLADE for exact term matching
- Combined in Qdrant with alpha weighting

### 3. Knowledge Graph
- Extracts entities: companies, metrics, dates, risks
- Temporal links for time-series analysis
- Neo4j for multi-hop graph traversals

### 4. Agentic Query Routing
- Classifies query complexity
- Decomposes multi-hop into sub-queries
- Routes to appropriate data source

### 5. Corrective RAG (CRAG)
- Cross-encoder reranking
- Relevance grader LLM
- Query rewriting fallback

### 6. Citation-Grounded Generation
- Inline citations `[1]`, `[2]`, etc.
- NLI hallucination checker
- Audit trail for all claims

## Evaluation

```bash
# Generate golden dataset
python scripts/evaluate.py --generate-dataset --dataset-size 100

# Run evaluation
python scripts/evaluate.py
```

Tracks metrics:
- Context Precision
- Context Recall
- Faithfulness
- Answer Relevance
- Hallucination Rate

## Services

| Service | Port | Purpose |
|---------|------|---------|
| Qdrant | 6333 | Vector database |
| Neo4j | 7474/7687 | Knowledge graph |
| Redis | 6379 | Caching |
| Langfuse | 3000/2000 | Observability |
| Phoenix | 6006 | RAG evaluation dashboard |
| Ollama | 11434 | Local LLMs |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run linting
ruff check src/
```

## License

MIT