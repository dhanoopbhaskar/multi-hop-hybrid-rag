# Free test corpora: SEC 10-K, IETF RFC, PubMed

This project ships two scripts that build a small, fully free test corpus and
load it into the RAG pipeline:

| Source | What is downloaded | Licence / cost |
|--------|--------------------|----------------|
| **SEC 10-K** | Latest annual report for each configured ticker, via `sec-edgar-downloader` | Public domain / free |
| **IETF RFC** | Selected RFCs from `rfc-editor.org` | IETF Trust / free |
| **PubMed** | Clinical-trial abstracts via NCBI E-utilities | Public abstracts / free |

All documents are normalised to Markdown so the pipeline's Docling-based
parser keeps section hierarchies and tables.

## 1. Prepare the corpus

```bash
# Installs the optional downloader dependency (already in requirements.txt)
.venv/bin/pip install -e ".[data]"

# Download everything using configs/test_datasets.yaml
.venv/bin/python scripts/prepare_datasets.py
```

Output:

```text
data/
├── corpus/
│   ├── sec/            # one Markdown file per 10-K
│   ├── rfc/            # one Markdown file per RFC
│   ├── pubmed/         # one Markdown file per clinical trial
│   └── manifest.json   # titles, URLs, checksums, XBRL facts, PMIDs
└── golden_dataset.json # starter query + ground_truth pairs
```

Defaults are defined in [`configs/test_datasets.yaml`](../configs/test_datasets.yaml):
AAPL/MSFT/NVDA 10-Ks, RFC 9110/8446/6749, and two PubMed topics. Override from
the command line:

```bash
# SEC only, for a different ticker set
.venv/bin/python scripts/prepare_datasets.py \
  --source sec --sec-tickers AAPL,MSFT,GOOGL

# A different RFC set
.venv/bin/python scripts/prepare_datasets.py --source rfc --rfc 9110,8446

# Reuse files that already exist instead of downloading again
.venv/bin/python scripts/prepare_datasets.py --skip-existing
```

The SEC loader normalises the most recent 10-K per ticker. `--sec-limit` can
request more filings from EDGAR, but only the newest primary document is
converted.

Set `SEC_USER_AGENT` (a descriptive User-Agent including a contact email) and
`NCBI_EMAIL` if you want to identify yourself to the APIs:

```bash
export SEC_USER_AGENT="your-name your-email@example.com"
export NCBI_EMAIL="your-email@example.com"
```

## 2. Ingest into the RAG pipeline

```bash
# Ingest up to 3 documents per source, vectors only (fast smoke test)
.venv/bin/python scripts/ingest_corpus.py --domain all --limit 3

# Preview without touching Qdrant
.venv/bin/python scripts/ingest_corpus.py --dry-run

# Rebuild the Qdrant collection first
.venv/bin/python scripts/ingest_corpus.py --reset

# Also run LLM entity extraction into Neo4j (slow / token-heavy)
.venv/bin/python scripts/ingest_corpus.py --domain sec --with-kg
```

Knowledge-graph extraction is **off by default** because the current extractor
makes one LLM call per document section. Vector ingestion always runs. An
ingestion report is written to `data/corpus/ingest_report.json`.

## 3. Query and evaluate

```bash
# Ask a question against the ingested corpus
.venv/bin/python scripts/main.py query \
  "Which company reported the highest R&D expense in its most recent 10-K?"

# Run the golden dataset through Ragas (default) or DeepEval
.venv/bin/python scripts/evaluate.py \
  --dataset-path data/golden_dataset.json --backend deepeval
```

`build_golden_dataset()` creates questions only from facts that are actually in
the downloaded documents: revenue / R&D / net income from SEC XBRL company
facts, RFC titles and publication dates from RFC headers, and PubMed journal,
year, and stated objectives from the abstracts. Extend or replace
`data/golden_dataset.json` once you have domain-specific questions.

## 4. Verified smoke test

The default setup was run end to end on this machine:

```text
Corpus       10 documents (3 SEC 10-K, 3 RFC, 4 PubMed)
Indexed      2,745 child chunks in Qdrant (dense + sparse/IDF)
Ingestion    10/10 documents, ~3 minutes with native Ollama embeddings
```

Example answers produced by `scripts/main.py query`:

| Query | Result |
|-------|--------|
| Apple FY2026 total revenue | "$478.834 billion ... period ended 2026-09-26" with citations |
| Highest R&D among AAPL/MSFT/NVDA | Apple $45.765B, Microsoft $35.562B, NVIDIA $18.497B |
| RFC 9110 title/date | "HTTP Semantics", June 2022 |
| PubMed PMID 42976418 objective | Correctly summarised from the abstract |

A three-question Ragas run (`data/golden_subset.json`) produced:

```json
{"context_precision": 0.833, "context_recall": 1.0,
 "faithfulness": 1.0, "hallucination_rate": 0.0}
```

Ragas 0.4.4 returns `answer_relevance` as `NaN` with the project's embedding
adapter; the other metrics are computed normally. Use the DeepEval backend if
you need answer relevance as well.

## Notes

- On macOS, the Docker `ollama` service is CPU-only and embeds at roughly
  0.3 chunks/s. Run Ollama natively (`ollama serve`, Metal-accelerated) and set
  `OLLAMA_API_BASE=http://127.0.0.1:11434` (or `EMBEDDING_BASE_URL=.../v1`) for
  roughly 30 chunks/s. The `.env.example` documents this.
- `data/` is git-ignored, so downloads never end up in version control.
- Re-running ingestion is idempotent: chunk IDs are deterministic, so points
  are updated instead of duplicated.
- The first SEC run downloads `companyfacts` JSON per ticker and caches it in
  `data/raw/sec/`. Companies with a March/June fiscal year work the same way as
  calendar-year companies because the metric selector accepts any 300–400 day
  duration reported on a 10-K.
- The environment's Python 3.15 cannot import `sentence-transformers` (a
  `dataclasses._MISSING_TYPE` incompatibility), so the cross-encoder reranker
  falls back to a lexical reranker. Use Python 3.11/3.12 if you want the
  BGE cross-encoder; retrieval and evaluation still work with the fallback.
- PMC full text and other free sources can be added later by extending
  `prepare_datasets.py` and the manifest; the ingestion script is source-agnostic.
