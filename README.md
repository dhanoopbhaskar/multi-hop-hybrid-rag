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
- Python 3.10–3.14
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

#### Embedding Backend

Embeddings are configured independently from the chat LLM. Use Ollama or a
local sentence-transformers model to avoid OpenAI embedding credits:

```bash
# Ollama (recommended here; no OpenAI credits needed)
ollama pull nomic-embed-text
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIM=768
OLLAMA_API_BASE=http://localhost:11434

# or a local sentence-transformers model
# EMBEDDING_PROVIDER=local
# EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
# EMBEDDING_DIM=384

# or OpenAI (requires credits)
# EMBEDDING_PROVIDER=openai
# EMBEDDING_MODEL=text-embedding-3-large
# EMBEDDING_DIM=3072
```

The Qdrant collection is created (or migrated) with named `dense` and `sparse`
vectors matching the configured dimension. If an older unnamed collection
exists it is recreated automatically by default; ingest again afterwards.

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

## Testing

### Unit & pipeline tests (no services, no API keys)

```bash
# Run the whole suite
pytest tests -q

# Just the mocked end-to-end pipeline tests
pytest tests/test_rag_pipeline.py -q
```

`tests/test_rag_pipeline.py` wires `MultiHopHybridRAG` with in-memory fakes for the
LLM, embedding model, vector store and KG extractor. It covers query routing,
sub-query execution, reranking, citation generation, the hallucination check,
caching, and document ingestion. No Docker, network or model downloads required.

### Live smoke test (requires infrastructure + API keys)

```bash
docker compose up -d
docker compose ps                  # qdrant, neo4j, redis should be healthy

python scripts/main.py info        # confirm provider/model from .env
python scripts/main.py ingest data/sample.pdf --doc-id sample
python scripts/main.py query "What was Company A's revenue in 2023?"
python scripts/main.py query "..." --format json
```

### Free real-world corpus (SEC 10-K + RFC + PubMed)

A setup for testing with entirely free public documents is documented in
[`DATASETS.md`](DATASETS.md):

```bash
python scripts/prepare_datasets.py          # download + normalise + golden set
python scripts/ingest_corpus.py --limit 3   # batch ingest into Qdrant
python scripts/evaluate.py --dataset-path data/golden_dataset.json
```

### Inspect each layer directly

```bash
# Qdrant collections / point count
curl -s localhost:6333/collections

# Neo4j entities
docker compose exec neo4j cypher-shell -u neo4j -p "$NEO4J_PASSWORD" \
  "MATCH (n) RETURN labels(n), count(*)"

# Redis query cache
docker compose exec redis redis-cli keys 'subq:*'
```

## Evaluation

```bash
# Generate a golden dataset template
python scripts/evaluate.py --generate-dataset --dataset-size 100

# Run real Ragas evaluation (default)
python scripts/evaluate.py --dataset-path data/golden_dataset.json

# Or use DeepEval
python scripts/evaluate.py --dataset-path data/golden_dataset.json --backend deepeval
```

`EvaluationPipeline.evaluate()` loads the dataset, runs every sampled query
through the live RAG system, and scores the actual answers/contexts with Ragas
or DeepEval. Tracks:

- Context Precision
- Context Recall
- Faithfulness
- Answer Relevance
- Hallucination Rate (`1 - faithfulness`)

Evaluation uses the same LLM and embedding backend as the RAG system, so it
needs a functioning provider (no hardcoded metric values).

## Services

The system runs on Docker Compose with the following infrastructure services:

### Vector Database: Qdrant

**Port:** 6333 (REST API), 6334 (Prometheus metrics)

**Purpose:** Hybrid vector storage combining dense embeddings with sparse BM25 vectors for optimal retrieval accuracy.

**Key Features:**
- **Hybrid Search:** Named dense (semantic) and sparse (lexical/BM25-style) vectors fused with Qdrant `query_points` + RRF prefetch (or weighted RRF when `alpha != 0.5`)
- **Vector Size:** Configurable via `EMBEDDING_DIM` (3072 for OpenAI `text-embedding-3-large`, 768 for `nomic-embed-text`)
- **Distance Metric:** Cosine similarity
- **Configuration:** See `qdrant_config.yaml` for performance tuning

**Access:**
- REST API: `http://localhost:6333`
- Python client: `qdrant-client` library
- Web UI (optional): Enable via Qdrant Web UI plugin

**Customization:**
```yaml
# In qdrant_config.yaml
vectors:
  size: 3072
  distance: Cosine
storage:
  performance:
    max_thread_count: 8
    search_memory_limit: 2000000000  # 2GB
    index_memory_limit: 1000000000   # 1GB
```

**Environment Variables:**
```bash
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=financial_filings_hybrid
```

---

### Knowledge Graph: Neo4j

**Ports:** 7474 (Browser HTTP), 7687 (Bolt Protocol)

**Purpose:** Multi-hop graph traversals for structured entity relationships (companies, metrics, dates, risks).

**Key Features:**
- **Entity Types:** Companies, Metrics, Dates, Tickers, Risk Factors
- **Relationships:** Financial metrics, temporal links, company comparisons
- **APOC Procedures:** Enabled for advanced graph operations
- **Schema Constraints:** Unique constraints on entity IDs, indexes on names/tickers

**Access:**
- Browser: `http://localhost:7474` (login: neo4j / password from `NEO4J_PASSWORD`)
- Bolt: `bolt://localhost:7687`
- Python: `neo4j` driver

**Graph Schema:**
```cypher
// Entities
(Company:Entity {id, name, ticker, confidence})
(Metric:Entity {id, name, value, unit, confidence})
(Date:Entity {id, date, year, quarter})

// Relationships
(Company)-[:HAS_METRIC]->(Metric)
(Company)-[:TRADING_IN_YEAR]->(Date)
(Metric)-[:TEMPORAL_LINK]->(Date)
```

**Environment Variables:**
```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=neo4j_password  # Change this!
```

---

### Caching Layer: Redis

**Port:** 6379

**Purpose:** Query result caching (5-minute TTL) and session storage for improved performance.

**Key Features:**
- **Sub-query Cache:** Caches individual sub-query results
- **TTL:** 5-minute expiration for freshness balance
- **Persistence:** RDB snapshots enabled

**Usage in Code:**
```python
# Caching with Redis
cache_key = f"subq:{sub_query.question}"
cached = redis.get(cache_key)
if cached:
    return json.loads(cached)

# Cache for 5 minutes
redis.setex(cache_key, 300, json.dumps(results))
```

**Environment Variables:**
```bash
REDIS_HOST=localhost
REDIS_PORT=6379
```

---

### Observability: Langfuse

**Ports:** 3000 (Web UI + API)

**Purpose:** LLM prompt/ response tracing, latency monitoring, and usage analytics.

**Key Features:**
- **Prompt Tracking:** Full visibility into user queries and system prompts
- **LLM Metrics:** Token usage, latency, cost tracking
- **Trace Visualization:** End-to-end tracing of query execution
- **Prompt Management:** Version control for system prompts

**Access:**
- Web UI: `http://localhost:3000`
- API: `http://localhost:3000/api/public`

**Usage:**
```python
from langfuse import Langfuse

langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    base_url="http://localhost:3000"
)

# Log query traces (Langfuse SDK v3+/v5)
langfuse.create_event(
    name="rag-query",
    input={"query": user_query},
    output={"response": answer, "sources": citations},
)
```

**Environment Variables:**
```bash
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_BASE_URL=http://localhost:3000
```

---

### RAG Evaluation: Arize Phoenix

**Port:** 6006

**Purpose:** RAG-specific evaluation metrics (faithfulness, relevance, hallucination rate) and model drift detection.

**Key Features:**
- **Evaluation Dataset Tracking:** Monitor golden dataset performance
- **Embeddings Viewer:** Analyze embedding clusters
- **Hallucination Detection:** Identify hallucinated claims in responses
- **Model Comparison:** A/B test different retriever/reader configurations

**Access:** `http://localhost:6006`

**Setup:**
```bash
# Start Ollama embeddings model for Phoenix
ollama pull mxbai-embed-large

# Phoenix will auto-detect embeddings from OpenTelemetry traces
```

**Environment Variables:**
```bash
PHOENIX_API_KEY=your_phoenix_api_key
```

---

### Local LLMs: Ollama

**Port:** 11434

**Purpose:** Run local LLMs for development, privacy-sensitive queries, or when API costs are a concern.

**Key Features:**
- **Local Inference:** No API calls required
- **Multiple Models:** Support for llama3, mistral, phoenix, etc.
- **Embeddings:** Local embedding models for vector search

**Recommended Models:**
```bash
# Chat models
ollama pull llama3.1:latest
ollama pull mistral:latest

# Embedding models (for retrieval)
ollama pull nomic-embed-text:latest
ollama pull mxbai-embed-large:latest
```

**Usage in Code:**
```python
# Configure to use Ollama
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1

# In code
client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/api"
)
```

**Environment Variables:**
```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:latest
OLLAMA_API_BASE=http://localhost:11434
```

---

### Relational Databases: PostgreSQL & ClickHouse

**PostgreSQL:** Port 5432 (internal only)

**Purpose:** Langfuse metadata storage and user management.

**ClickHouse:** Ports 8123 (HTTP), 9000 (Native)

**Purpose:** Langfuse analytics backend for fast metric aggregation.

**Environment Variables:**
```bash
# PostgreSQL (managed by docker-compose)
POSTGRES_USER=langfuse
POSTGRES_PASSWORD=langfuse
POSTGRES_DB=langfuse

# ClickHouse (managed by docker-compose)
CLICKHOUSE_USER=default
CLICKHOUSE_PASSWORD=clickhouse_password
```

---

### Service Dependencies

```mermaid
graph TD
    A[User Query] --> B[RAG Pipeline]
    B --> C[Qdrant<br/>Vector Search]
    B --> D[Neo4j<br/>Graph Traversal]
    B --> E[Redis<br/>Caching]
    B --> F["LLM Provider<br/>(OpenAI/DeepSeek/Ollama)"]
    F --> G[Langfuse<br/>Observability]
    C --> H[Phoenix<br/>Evaluation]
    D --> H
```

### Starting All Services

```bash
# Start infrastructure
docker compose up -d

# Verify services are healthy
docker compose ps

# Wait for services to be ready (typically 60-90 seconds for all)
python scripts/setup.py

# Or check health manually
curl http://localhost:6333/readyz     # Qdrant
curl http://localhost:7474           # Neo4j
redis-cli ping                       # Redis
curl http://localhost:3000/api/health # Langfuse
curl http://localhost:6006/health    # Phoenix
ollama list                          # Ollama
```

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