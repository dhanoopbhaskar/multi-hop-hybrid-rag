# LLM Provider Configuration Guide

This document explains how to configure and use different LLM providers with the Multi-Hop Hybrid RAG System.

## Quick Setup for DeepSeek

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your DeepSeek API key
# Get your key from https://platform.deepseek.com/
```

### DeepSeek Configuration

```bash
# Required
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat  # Options: deepseek-chat, deepseek-coder
DEEPSEEK_API_KEY=sk-your-api-key-here

# Optional
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
TEMPERATURE=0.1
MAX_TOKENS=4000
```

### Running with DeepSeek

```bash
# Set environment variables
export LLM_PROVIDER=deepseek
export LLM_MODEL=deepseek-chat
export DEEPSEEK_API_KEY=your_key_here

# Ingest documents
python scripts/main.py ingest /path/to/10k.pdf --doc-id company_a_2024

# Query
python scripts/main.py query "Compare Company A's R&D spend to Company B's between 2022-2024"
```

## Available Providers

### 1. OpenAI
```bash
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini   # Options: gpt-4o, gpt-4-turbo, gpt-3.5-turbo
OPENAI_API_KEY=your_openai_key
```

### 2. DeepSeek
```bash
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat  # Options: deepseek-chat, deepseek-coder
DEEPSEEK_API_KEY=your_deepseek_key
```

### 3. Anthropic
```bash
LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-5-sonnet-20241022
ANTHROPIC_API_KEY=your_anthropic_key
```

### 4. Google Gemini
```bash
LLM_PROVIDER=google
LLM_MODEL=gemini-1.5-flash  # Options: gemini-1.5-flash, gemini-1.5-pro
GOOGLE_API_KEY=your_google_key
```

### 5. Ollama (Local)
```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:latest  # Any local model
OLLAMA_API_BASE=http://localhost:11434
```

## DeepSeek Model Comparison

| Model | Best For | Context Window | Cost (per 1K tokens) |
|-------|----------|----------------|---------------------|
| `deepseek-chat` | General Q&A, reasoning | 256K | ~$0.001 prompt |
| `deepseek-coder` | Code generation | 16K | ~$0.001 prompt |

## Provider-Specific Notes

### DeepSeek
- **API Endpoint**: https://api.deepseek.com/v1
- **Pricing**: Very competitive (~$0.001 per 1K tokens)
- **Free Tier**: 50,000 calls/month
- **Key Features**: 256K context window, good reasoning

### OpenAI
- **API Endpoint**: https://api.openai.com/v1
- **Models**: All GPT models available
- **Use Case**: When you need the latest capabilities

### Anthropic
- **API Endpoint**: https://api.anthropic.com/v1
- **Models**: Claude 3.5 Sonnet (recommended), Claude 3 Opus
- **Use Case**: High-quality reasoning and safety

### Google Gemini
- **API Endpoint**: https://generativelanguage.googleapis.com/v1beta
- **Models**: Gemini 1.5 Flash (fast/cheap), Gemini 1.5 Pro (most capable)
- **Use Case**: Multimodal capabilities, cost efficiency

### Ollama
- **Requirements**: Docker or native Ollama installation
- **Models**: llama3.1, mistral, qwen, etc.
- **Use Case**: Privacy, no API costs, offline operation

## Switching Providers

Simply change the `LLM_PROVIDER` and corresponding key:

```bash
# Switch to Claude
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=your_key

# Switch to local Ollama
export LLM_PROVIDER=ollama
export LLM_MODEL=llama3.1:latest
```

## Verification

Run the info command to check your configuration:

```bash
python scripts/main.py info
```

## Troubleshooting

### API Key Issues
- Ensure you're using the correct variable name for your provider
- Check that your API key has proper permissions

### Rate Limits
- OpenAI: Check your account limits
- DeepSeek: 50K free calls/month, then pay-as-you-go
- Anthropic: Check usage limits in dashboard

### Connection Issues
- Verify your internet connection
- Check API status pages for outages
- For Ollama: ensure the service is running (`ollama serve`)

### Model Not Found
- Verify the model name matches exactly
- Check if the model is available in your region/account