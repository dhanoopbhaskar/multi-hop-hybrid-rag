from pydantic_settings import BaseSettings
from typing import Optional, Literal
import os


class Settings(BaseSettings):
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        # The .env also holds docker-compose secrets that are not app settings.
        "extra": "ignore",
    }
    
    # LLM Settings - Multi-provider support
    LLM_PROVIDER: Literal["openai", "deepseek", "anthropic", "google", "ollama"] = "deepseek"
    LLM_MODEL: str = "deepseek-chat"
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = None
    DEEPSEEK_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None
    
    # Provider-specific endpoints
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com/v1"
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com/v1"
    GOOGLE_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"
    OLLAMA_API_BASE: str = "http://localhost:11434"
    
    # Model generation settings
    EMBEDDING_MODEL_SIZE: str = "3072"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 4000
    
    # Embedding model. Provider options:
    #   openai -> hosted OpenAI-compatible /embeddings API
    #   ollama -> local Ollama server (OpenAI-compatible endpoint)
    #   local  -> sentence-transformers model
    EMBEDDING_PROVIDER: Literal["openai", "ollama", "local"] = "openai"
    EMBEDDING_MODEL: str = "text-embedding-3-large"
    EMBEDDING_DIM: int = 3072
    EMBEDDING_BASE_URL: Optional[str] = None
    EMBEDDING_API_KEY: Optional[str] = None
    EMBEDDING_BATCH_SIZE: int = 64
    
    # Vector Store Settings
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "financial_filings_hybrid"
    
    # Neo4j Settings
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "neo4j_password"
    
    # Redis Settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    
    # Reranker Settings
    RERANKER_MODEL: str = "BAAI/bge-reranker-large"
    
    # Chunk Settings
    CHUNK_SIZE: int = 256
    CHUNK_OVERLAP: int = 50
    PARENT_CHUNK_SIZE: int = 1024
    
    # Evaluation Settings
    GOLDEN_DATASET_SIZE: int = 100
    
    # Observability
    LANGFUSE_PUBLIC_KEY: Optional[str] = None
    LANGFUSE_SECRET_KEY: Optional[str] = None
    LANGFUSE_BASE_URL: str = "http://localhost:3000"
    PHOENIX_API_KEY: Optional[str] = None


# Create instance
settings = Settings()