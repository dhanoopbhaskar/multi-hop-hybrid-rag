#!/usr/bin/env python3
"""
Setup script for initializing the Multi-Hop Hybrid RAG System.
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: list, check: bool = True, timeout: int = 300, capture: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command."""
    print(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=timeout
        )
        if check and result.returncode != 0:
            print(f"Error: {result.stderr}")
            sys.exit(1)
        return result
    except subprocess.TimeoutExpired:
        print(f"Error: Command timed out after {timeout} seconds")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"Error: Command not found: {e}")
        sys.exit(1)


def create_virtualenv():
    """Create virtual environment if it doesn't exist."""
    venv_path = Path(".venv")
    if venv_path.exists():
        print(f"Virtual environment already exists at .venv")
        return venv_path
    
    print(f"Creating virtual environment at .venv...")
    run_command([sys.executable, "-m", "venv", ".venv"])
    print(f"Created: .venv")
    return venv_path


def setup_directories():
    """Create required directories."""
    dirs = [
        "data",
        "data/qdrant",
        "data/neo4j",
        "data/neo4j/data",
        "data/neo4j/logs",
        "data/neo4j/plugins",
        "data/redis",
        "data/langfuse",
        "data/clickhouse",
        "data/ollama",
        "data/phoenix",
        "data/embeddings",
        "notebooks",
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"Created: {dir_path}")


def create_env_file():
    """Create .env file with required environment variables."""
    env_file = Path(".env")
    if env_file.exists():
        print(".env file already exists")
        return
    
    content = """# Multi-Hop Hybrid RAG Environment Configuration

# OpenAI API (or any LLM provider)
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini

# Embeddings (OpenAI by default; switch to Ollama/local to avoid credits)
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=3072
# For local Ollama embeddings:
# EMBEDDING_PROVIDER=ollama
# EMBEDDING_MODEL=nomic-embed-text
# EMBEDDING_DIM=768
# OLLAMA_API_BASE=http://localhost:11434

# Optional: Other providers
# ANTHROPIC_API_KEY=your_key
# COHERE_API_KEY=your_key

# Qdrant (default settings)
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Neo4j (default settings)
NEO4J_PASSWORD=neo4j_password

# Redis
REDIS_HOST=localhost
REDIS_PORT=6379

# Langfuse (optional)
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_BASE_URL=http://localhost:3000

# Arize Phoenix (optional)
PHOENIX_API_KEY=your_api_key
"""
    with open(env_file, "w") as f:
        f.write(content)
    print(f"Created: {env_file}")
    print("Please update the API keys before running!")


def install_dependencies(venv_path: Path):
    """Install Python dependencies in the virtual environment."""
    if venv_path.exists():
        # Use the virtual environment's Python
        if sys.platform == "win32":
            pip_executable = venv_path / "Scripts" / "pip"
        else:
            pip_executable = venv_path / "bin" / "pip"
        
        run_command([str(pip_executable), "install", "--upgrade", "pip", "--quiet"])
        run_command([str(pip_executable), "install", "-e", ".", "--quiet"])
    else:
        run_command([sys.executable, "-m", "pip", "install", "-e", ".", "--quiet"])
    print("Dependencies installed")


def start_infrastructure():
    """Start infrastructure services using docker compose."""
    try:
        # Check if docker is available
        result = subprocess.run(["docker", "--version"], capture_output=True)
        if result.returncode != 0:
            print("docker not found. Skipping infrastructure startup.")
            print("Please start services manually: docker compose up -d")
            return
        
        print("Starting infrastructure services...")
        # Use subprocess.Popen to avoid output buffering issues with docker compose
        process = subprocess.Popen(
            ["docker", "compose", "up", "-d"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        try:
            stdout, stderr = process.communicate(timeout=120)
            if process.returncode != 0:
                print(f"Warning: docker compose returned non-zero exit code: {stderr}")
            else:
                print("Infrastructure services started successfully")
        except subprocess.TimeoutExpired:
            process.kill()
            print("Warning: docker compose timed out, checking if containers are running...")
            # Check if containers are actually running despite the timeout
            result = subprocess.run(
                ["docker", "ps", "--format", "table {{.Names}}\\t{{.Status}}"],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print("Running containers:")
                print(result.stdout)
            return
        
    except FileNotFoundError:
        print("docker compose not found. Skipping infrastructure startup.")
        print("Please start services manually: docker compose up -d")
    except Exception as e:
        print(f"Warning: Could not start infrastructure: {e}")


def wait_for_services(timeout: int = 180):
    """Wait for critical services to be healthy."""
    import time
    
    critical_services = ["qdrant", "neo4j", "redis"]
    print(f"\nWaiting for services to be healthy...")
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        all_healthy = True
        for service in critical_services:
            # First try health check (if available)
            result = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Health.Status}}", service],
                capture_output=True,
                text=True
            )
            status = result.stdout.strip() if result.returncode == 0 else ""
            
            if status == "healthy":
                print(f"  ✓ {service}: healthy")
            elif status == "starting":
                print(f"  ⏳ {service}: starting...")
                all_healthy = False
            elif status == "unhealthy":
                print(f"  ✗ {service}: unhealthy")
                all_healthy = False
            elif not status:
                # Health check not available, check if container is running
                cont_result = subprocess.run(
                    ["docker", "inspect", "--format", "{{.State.Status}}", service],
                    capture_output=True,
                    text=True
                )
                container_status = cont_result.stdout.strip()
                if container_status == "running":
                    print(f"  ✓ {service}: running (no health check)")
                elif container_status == "starting":
                    print(f"  ⏳ {service}: starting...")
                    all_healthy = False
                elif container_status == "exited":
                    print(f"  ✗ {service}: exited")
                    all_healthy = False
                else:
                    print(f"  ? {service}: {container_status}")
                    all_healthy = False
            else:
                print(f"  ? {service}: {status}")
        
        if all_healthy:
            print("All critical services are healthy!")
            return True
        
        time.sleep(5)
    
    print(f"Timeout waiting for services. Some services may not be ready.")
    return False


def download_ollama_models():
    """Download recommended Ollama models."""
    # Check if ollama is installed
    try:
        subprocess.run(["ollama", "list"], capture_output=True)
    except FileNotFoundError:
        print("Ollama not found. Skip model downloads.")
        return
    
    models = [
        "llama3.1:latest",
        "mxbai-embed-large:latest",
        "nomic-embed-text:latest",
    ]
    
    for model in models:
        print(f"Pulling {model}...")
        subprocess.run(["ollama", "pull", model])


def main():
    """Main setup routine."""
    print("=" * 60)
    print("Multi-Hop Hybrid RAG System Setup")
    print("=" * 60)
    
    print("\n1. Creating directories...")
    setup_directories()
    
    print("\n2. Creating .env file...")
    create_env_file()
    
    print("\n3. Creating virtual environment...")
    venv_path = create_virtualenv()
    
    print("\n4. Installing dependencies...")
    install_dependencies(venv_path)
    
    print("\n5. Starting infrastructure services...")
    start_infrastructure()
    
    print("\n5b. Waiting for services to be ready...")
    wait_for_services()
    
    print("\n6. Downloading Ollama models (optional)...")
    download_ollama_models()
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Update .env with your API keys")
    print("  2. Services are ready:")
    print("     - Qdrant: http://localhost:6333")
    print("     - Neo4j: bolt://localhost:7687")
    print("     - Langfuse: http://localhost:3000")
    print("  3. Ingest documents:")
    if sys.platform == "win32":
        print("     .venv\\Scripts\\python.exe scripts/main.py ingest /path/to/10k.pdf")
    else:
        print("     .venv/bin/python scripts/main.py ingest /path/to/10k.pdf")
    print("  4. Query the system:")
    if sys.platform == "win32":
        print("     .venv\\Scripts\\python.exe scripts/main.py query 'Your multi-hop question'")
    else:
        print("     .venv/bin/python scripts/main.py query 'Your multi-hop question'")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()