#!/usr/bin/env python3
"""
Batch-ingest the prepared test corpus into the RAG pipeline.

The pipeline's ``ingest_document`` handles one file at a time, so this script
walks ``data/corpus/manifest.json`` (produced by ``prepare_datasets.py``) and
ingests each normalised Markdown document into Qdrant and, optionally, Neo4j.

Knowledge-graph extraction is opt-in because the current extractor makes one
LLM call per document section, which makes a first smoke test slow and
expensive.  Vector ingestion always runs.

Examples
--------
    # Ingest 3 documents per source, vectors only
    python scripts/ingest_corpus.py --domain all --limit 3

    # Rebuild the Qdrant collection, then ingest everything
    python scripts/ingest_corpus.py --reset

    # Also run LLM-based entity extraction into Neo4j
    python scripts/ingest_corpus.py --domain sec --with-kg
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Running `python scripts/<name>.py` puts scripts/ (not the project root) on
# sys.path, so make the project's `src`, `configs`, and `scripts` packages
# importable regardless of how the script is invoked.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

logger = logging.getLogger("ingest_corpus")


class _NoOpKnowledgeGraphExtractor:
    """Stub used when KG extraction is disabled."""

    def extract_from_chunk(self, chunk_text: str):
        return [], []


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def load_manifest(corpus_dir: Path) -> Dict[str, Any]:
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found. Run scripts/prepare_datasets.py first."
        )
    with manifest_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload.get("documents"), list):
        raise ValueError(f"Manifest has no 'documents' list: {manifest_path}")
    return payload


def select_documents(
    documents: Sequence[Dict[str, Any]],
    domains: Sequence[str],
    per_domain_limit: Optional[int],
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for domain in domains:
        matching = [
            doc for doc in documents if doc.get("source") == domain
        ]
        matching.sort(key=lambda doc: doc.get("doc_id", ""))
        if per_domain_limit is not None and per_domain_limit > 0:
            matching = matching[:per_domain_limit]
        selected.extend(matching)
    return selected


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-ingest the prepared SEC/RFC/PubMed test corpus."
    )
    parser.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR))
    parser.add_argument(
        "--domain",
        default="all",
        help="Comma-separated domains: all, sec, rfc, pubmed",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum documents per domain (default: all)",
    )
    parser.add_argument(
        "--doc-id",
        default=None,
        help="Comma-separated doc IDs to ingest (overrides --domain/--limit)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Attempts per document before reporting a failure (default: 2)",
    )
    parser.add_argument(
        "--with-kg",
        action="store_true",
        help="Run LLM entity extraction into Neo4j (slow / token-heavy)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the Qdrant collection before ingesting",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help="Where to write a JSON ingestion report (default: <corpus>/ingest_report.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the files that would be ingested and exit",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    corpus_dir = Path(args.corpus_dir)
    try:
        manifest = load_manifest(corpus_dir)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    domain_arg = args.domain.strip().lower()
    domains = (
        ["sec", "rfc", "pubmed"]
        if domain_arg == "all"
        else [item.strip() for item in domain_arg.split(",") if item.strip()]
    )
    unknown = set(domains) - {"sec", "rfc", "pubmed"}
    if unknown:
        logger.error("Unknown domain(s): %s", ", ".join(sorted(unknown)))
        return 2

    documents = select_documents(
        manifest["documents"], domains, args.limit
    )
    if args.doc_id:
        wanted = {
            item.strip() for item in args.doc_id.split(",") if item.strip()
        }
        documents = [
            doc for doc in documents if doc["doc_id"] in wanted
        ]
        missing = wanted - {doc["doc_id"] for doc in documents}
        if missing:
            logger.error(
                "Unknown doc ID(s): %s", ", ".join(sorted(missing))
            )
            return 2
    if not documents:
        logger.error("No documents selected; nothing to ingest")
        return 1

    logger.info(
        "Selected %s document(s): %s",
        len(documents),
        ", ".join(doc["doc_id"] for doc in documents),
    )

    if args.dry_run:
        for doc in documents:
            path = corpus_dir / doc["path"]
            marker = "ok" if path.exists() else "MISSING"
            print(f"[{marker}] {doc['source']:<7} {doc['doc_id']} -> {path}")
        return 0

    # Import here so --dry-run does not need Qdrant/Ollama to be reachable.
    from scripts.main import create_rag_system

    logger.info("Initialising RAG system...")
    rag = create_rag_system()

    if args.reset:
        logger.info(
            "Recreating Qdrant collection %s",
            rag.vector_store.collection_name,
        )
        try:
            rag.vector_store.client.delete_collection(
                rag.vector_store.collection_name
            )
        except Exception:
            logger.debug("Collection did not exist", exc_info=True)
        rag.vector_store._ensure_collection_exists()

    if not args.with_kg:
        logger.info(
            "KG extraction disabled (pass --with-kg to enable LLM extraction)"
        )
        rag._kg_extractor = _NoOpKnowledgeGraphExtractor()

    results: List[Dict[str, Any]] = []
    started = time.time()
    for index, doc in enumerate(documents, start=1):
        path = corpus_dir / doc["path"]
        if not path.exists():
            logger.error("Missing document file: %s", path)
            results.append(
                {
                    "doc_id": doc["doc_id"],
                    "status": "missing",
                    "path": str(path),
                }
            )
            continue

        logger.info(
            "[%s/%s] Ingesting %s (%s)", index, len(documents),
            doc["doc_id"], doc["source"],
        )
        doc_started = time.time()
        attempts = max(1, int(args.retries))
        last_error: Optional[str] = None
        for attempt in range(1, attempts + 1):
            try:
                stats = rag.ingest_document(
                    str(path), doc_id=doc["doc_id"]
                )
                elapsed = round(time.time() - doc_started, 2)
                results.append(
                    {
                        "doc_id": doc["doc_id"],
                        "source": doc["source"],
                        "status": "ok",
                        "attempts": attempt,
                        "elapsed_seconds": elapsed,
                        "stats": stats,
                    }
                )
                logger.info(
                    "  %s sections, %s child chunks in %ss",
                    stats.get("section_chunks"),
                    stats.get("child_chunks"),
                    elapsed,
                )
                last_error = None
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Ingestion attempt %s/%s failed for %s: %s",
                    attempt,
                    attempts,
                    doc["doc_id"],
                    last_error,
                )
                if attempt < attempts:
                    time.sleep(2)

        if last_error is not None:
            logger.error(
                "Ingestion failed for %s after %s attempt(s)",
                doc["doc_id"],
                attempts,
            )
            results.append(
                {
                    "doc_id": doc["doc_id"],
                    "source": doc["source"],
                    "status": "error",
                    "attempts": attempts,
                    "error": last_error,
                }
            )

    total_elapsed = round(time.time() - started, 2)
    report = {
        "started_at": manifest.get("generated_at"),
        "elapsed_seconds": total_elapsed,
        "num_documents": len(documents),
        "num_ok": sum(1 for row in results if row["status"] == "ok"),
        "num_failed": sum(1 for row in results if row["status"] != "ok"),
        "with_kg": bool(args.with_kg),
        "results": results,
    }
    report_path = (
        Path(args.report_path)
        if args.report_path
        else corpus_dir / "ingest_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nIngestion summary")
    print("-" * 40)
    print(f"  documents : {report['num_documents']}")
    print(f"  succeeded : {report['num_ok']}")
    print(f"  failed    : {report['num_failed']}")
    print(f"  elapsed   : {total_elapsed}s")
    print(f"  report    : {report_path}")
    print("\nNext: python scripts/main.py query \"...\"")
    print(
        "  or: python scripts/evaluate.py --dataset-path data/golden_dataset.json"
    )
    return 0 if report["num_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
