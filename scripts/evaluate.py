#!/usr/bin/env python3
"""
Evaluation pipeline for RAG system.
Generates golden dataset and tracks metrics across changes.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Running `python scripts/<name>.py` puts scripts/ (not the project root) on
# sys.path, so make `src`, `configs`, and `scripts` importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.rag_pipeline import EvaluationPipeline, MultiHopHybridRAG
from scripts.main import create_rag_system
from configs.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_golden_dataset(
    output_path: str,
    size: int = 100,
    domains: list = None
) -> None:
    """Generate synthetic golden dataset using RAGAS or DeepEval."""
    
    if domains is None:
        domains = [
            "Company financial performance comparison",
            "Supply chain risk disclosures",
            "Capital expenditure analysis",
            "Risk factor evolution",
            "Revenue recognition changes",
        ]
    
    # In production, use Ragas or DeepEval to generate
    # For now, create template
    dataset = []
    
    for i in range(size):
        domain = domains[i % len(domains)]
        item = {
            "query": f"How did {domain} between companies? Provide comparative analysis.",
            "ground_truth": f"Based on SEC 10-K filings, {domain} shows significant variation...",
            "metadata": {
                "domain": domain,
                "complexity": "multi_hop" if "comparative" in domain.lower() else "single_hop"
            }
        }
        dataset.append(item)
    
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)
    
    logger.info(f"Generated {size} queries to {output_path}")


def evaluate_rag(
    rag_system: MultiHopHybridRAG,
    golden_dataset_path: str,
    output_path: str = None,
    backend: str = "ragas",
) -> dict:
    """Evaluate RAG system against golden dataset."""
    
    with open(golden_dataset_path) as f:
        dataset = json.load(f)
    if isinstance(dataset, dict):
        for key in ("samples", "data", "examples", "questions"):
            if isinstance(dataset.get(key), list):
                dataset = dataset[key]
                break
    dataset_size = len(dataset) if isinstance(dataset, list) else 0
    
    pipeline = EvaluationPipeline(golden_dataset_path, backend=backend)
    results = pipeline.evaluate(rag_system, sample_size=dataset_size or 100)
    
    # Log results
    result_data = {
        "metrics": vars(results),
        "dataset_size": dataset_size,
        "backend": backend,
        "timestamp": pipeline.metrics_history[-1]["timestamp"],
    }
    
    if output_path:
        with open(output_path, "w") as f:
            json.dump(result_data, f, indent=2)
    
    return result_data


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation Pipeline")
    parser.add_argument("--generate-dataset", action="store_true", help="Generate golden dataset")
    parser.add_argument("--dataset-size", type=int, default=100, help="Dataset size")
    parser.add_argument("--dataset-path", default="data/golden_dataset.json", help="Dataset path")
    parser.add_argument("--output-path", default="data/evaluation_results.json", help="Results output path")
    parser.add_argument(
        "--backend",
        choices=["ragas", "deepeval"],
        default="ragas",
        help="Evaluation framework to use",
    )
    
    args = parser.parse_args()
    
    if args.generate_dataset:
        generate_golden_dataset(args.dataset_path, args.dataset_size)
        return
    
    # Run evaluation
    logger.info("Loading RAG system for evaluation...")
    rag = create_rag_system()  # Import from main.py
    
    results = evaluate_rag(
        rag,
        args.dataset_path,
        args.output_path,
        backend=args.backend,
    )
    logger.info(f"Evaluation results: {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()