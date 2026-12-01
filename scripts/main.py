#!/usr/bin/env python3
"""
Main entry point for Multi-Hop Hybrid RAG System.
Supports multiple LLM providers including DeepSeek, OpenAI, Anthropic, Google, and Ollama.
"""

import argparse
import asyncio
import logging
import json
import os
import sys
from pathlib import Path
from typing import Optional, Protocol

# Running `python scripts/<name>.py` puts scripts/ (not the project root) on
# sys.path, so make `src`, `configs`, and `scripts` importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

# scripts/main.py reads configuration from the process environment, so load
# the project .env before any getenv() calls (configs.settings loads it too).
load_dotenv()

from src.data_ingestion.parser import DocumentParser, SemanticChunker, ParsedChunk
from src.embeddings.vector_store import HybridVectorStore, EmbeddingModel
from src.knowledge_graph.extractor import KnowledgeGraphExtractor
from src.agents.query_router import QueryRouterAgent, DecomposedQuery, SubQuery
from src.rerankers.crag import CRAGPipeline, RerankedResult, NLIHallucinationChecker
from src.pipeline.rag_pipeline import MultiHopHybridRAG, RAGResponse
from configs.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMClientProtocol(Protocol):
    """Protocol for LLM clients to ensure consistent interface."""
    def generate(self, prompt: str, temperature: Optional[float] = None, 
                 max_tokens: Optional[int] = None) -> str:
        ...


def create_deepseek_client(api_key: str, base_url: str = "https://api.deepseek.com/v1") -> "OpenAI":
    """Create DeepSeek-compatible OpenAI client."""
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url)


def create_openai_client(api_key: str) -> "OpenAI":
    """Create standard OpenAI client."""
    from openai import OpenAI
    return OpenAI(api_key=api_key)


def create_anthropic_client(api_key: str) -> "OpenAI":
    """Create Anthropic-compatible OpenAI client."""
    from openai import OpenAI
    return OpenAI(
        api_key=api_key,
        base_url="https://api.anthropic.com/v1"
    )


def create_google_client(api_key: str) -> "OpenAI":
    """Create Google-compatible OpenAI client."""
    from openai import OpenAI
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta"
    )


def create_ollama_client(base_url: str = "http://localhost:11434") -> "OpenAI":
    """Create Ollama-compatible OpenAI client."""
    from openai import OpenAI
    return OpenAI(
        api_key="ollama",  # Ollama requires a key but ignores it
        base_url=f"{base_url}/api"
    )


class LLMWrapper:
    """Wrapper for OpenAI-compatible LLM clients."""
    
    def __init__(self, client, model: str, temperature: float = 0.1, 
                 max_tokens: int = 1000, provider: str = "openai"):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.provider = provider
    
    def generate(self, prompt: str, temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None) -> str:
        """Generate text from the LLM."""
        
        if self.provider == "ollama":
            # Ollama uses a different API format
            import requests
            response = requests.post(
                f"{self.client.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {
                        "temperature": temperature or self.temperature,
                        "num_predict": max_tokens or self.max_tokens
                    }
                }
            )
            return response.json()["choices"][0]["message"]["content"]
        
        elif self.provider == "google":
            # Google uses different parameter names
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature or self.temperature,
                max_output_tokens=max_tokens or self.max_tokens
            )
            return response.choices[0].message.content
        
        else:
            # Standard OpenAI/DeepSeek/Anthropic format
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens
            )
            return response.choices[0].message.content


def get_llm_client() -> LLMClientProtocol:
    """
    Factory function to create LLM client based on provider.
    
    Supported providers:
    - openai: OpenAI models (gpt-4o, gpt-4, gpt-3.5-turbo)
    - deepseek: DeepSeek models (deepseek-chat, deepseek-coder)
    - anthropic: Anthropic models (claude-3.5-sonnet, claude-3-opus)
    - google: Google models (gemini-1.5-flash, gemini-1.5-pro)
    - ollama: Local Ollama models (llama3.1, mistral, etc.)
    """
    
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Select the key that belongs to the configured provider. Falling back to
    # OPENAI_API_KEY first (as the old code did) sends the wrong key to
    # DeepSeek/Anthropic and produces a confusing 401.
    provider_keys = {
        "openai": ("OPENAI_API_KEY",),
        "deepseek": ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"),
        "google": ("GOOGLE_API_KEY", "OPENAI_API_KEY"),
        "ollama": ("OLLAMA_API_KEY", "OPENAI_API_KEY"),
    }
    api_key = next(
        (
            os.getenv(name)
            for name in provider_keys.get(provider, ("OPENAI_API_KEY",))
            if os.getenv(name)
        ),
        None,
    )
    
    # Create appropriate client based on provider
    if provider == "deepseek":
        logger.info(f"Creating DeepSeek client for model: {model}")
        client = create_deepseek_client(
            api_key=api_key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        )
    elif provider == "anthropic":
        logger.info(f"Creating Anthropic client for model: {model}")
        client = create_anthropic_client(api_key)
    elif provider == "google":
        logger.info(f"Creating Google client for model: {model}")
        client = create_google_client(api_key)
    elif provider == "ollama":
        logger.info(f"Creating Ollama client for model: {model}")
        client = create_ollama_client(
            base_url=os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
        )
    else:  # default to OpenAI
        logger.info(f"Creating OpenAI client for model: {model}")
        client = create_openai_client(api_key)
    
    # Wrap the client
    temperature = float(os.getenv("TEMPERATURE", "0.1"))
    max_tokens = int(os.getenv("MAX_TOKENS", "4000"))
    
    return LLMWrapper(
        client=client,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        provider=provider
    )


def create_rag_system() -> MultiHopHybridRAG:
    """Initialize the RAG system with all components."""
    
    # Initialize LLM client (supports DeepSeek, OpenAI, Anthropic, Google, Ollama)
    llm_wrapper = get_llm_client()
    
    # Initialize embedding model
    embedding_model = EmbeddingModel(
        model_name=settings.EMBEDDING_MODEL,
        api_key=settings.EMBEDDING_API_KEY or os.getenv("OPENAI_API_KEY"),
        provider=settings.EMBEDDING_PROVIDER,
        base_url=settings.EMBEDDING_BASE_URL,
        dimension=settings.EMBEDDING_DIM,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
    )
    
    # Initialize vector store
    vector_store = HybridVectorStore(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        collection_name=settings.QDRANT_COLLECTION,
        vector_size=embedding_model.dimension,
    )
    
    # Return RAG system
    return MultiHopHybridRAG(
        llm_client=llm_wrapper,
        vector_store=vector_store,
        embedding_model=embedding_model,
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USER,
        neo4j_password=settings.NEO4J_PASSWORD,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Hop Hybrid RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
LLM Provider Configuration:
  Set LLM_PROVIDER to one of: openai, deepseek, anthropic, google, ollama
  
  Example for DeepSeek:
    export LLM_PROVIDER=deepseek
    export LLM_MODEL=deepseek-chat
    export OPENAI_API_KEY=your_deepseek_api_key
    export TEMPERATURE=0.1
    export MAX_TOKENS=4000
  
Examples:
  # Ingest documents
  python scripts/main.py ingest /path/to/10k.pdf --doc-id company_a_2024
  
  # Query with DeepSeek
  python scripts/main.py query "Compare Company A's R&D spend to Company B's between 2022-2024"
  
  # Use OpenAI
  export LLM_PROVIDER=openai
  python scripts/main.py query "Your question here"
        """
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("path", help="Path to document(s)")
    ingest_parser.add_argument("--doc-id", help="Optional document ID")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument("question", help="Question to ask")
    query_parser.add_argument("--format", choices=["text", "json"], default="text")
    
    # Provider info command
    info_parser = subparsers.add_parser("info", help="Show LLM provider info")
    
    # List documents
    list_parser = subparsers.add_parser("list", help="List indexed documents")
    
    args = parser.parse_args()
    
    if args.command == "info":
        print(f"LLM Provider: {os.getenv('LLM_PROVIDER', 'openai')}")
        print(f"LLM Model: {os.getenv('LLM_MODEL', 'gpt-4o-mini')}")
        print(f"Temperature: {os.getenv('TEMPERATURE', '0.1')}")
        print(f"Max Tokens: {os.getenv('MAX_TOKENS', '4000')}")
        print(
            "Embedding Provider: "
            f"{os.getenv('EMBEDDING_PROVIDER', 'openai')}"
        )
        print(
            "Embedding Model: "
            f"{os.getenv('EMBEDDING_MODEL', 'text-embedding-3-large')}"
        )
        print(f"Embedding Dim: {os.getenv('EMBEDDING_DIM', '3072')}")
        print("\nSupported providers: openai, deepseek, anthropic, google, ollama")
        return
    
    if args.command == "ingest":
        rag = create_rag_system()
        result = rag.ingest_document(args.path, args.doc_id)
        print(json.dumps(result, indent=2))
    
    elif args.command == "query":
        rag = create_rag_system()
        response = rag.query(args.question)
        
        if args.format == "json":
            output = {
                "answer": response.answer,
                "citations": response.citations,
                "confidence": response.confidence,
                "is_hallucination_free": response.is_hallucination_free,
            }
            print(json.dumps(output, indent=2))
        else:
            print(response.answer)
            if response.citations:
                print(f"\nCitations: {response.citations}")
    
    elif args.command == "list":
        rag = create_rag_system()
        # List collections from vector store
        collections = rag.vector_store.client.get_collections()
        print("Indexed collections:")
        for c in collections.collections:
            print(f"  - {c.name}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()