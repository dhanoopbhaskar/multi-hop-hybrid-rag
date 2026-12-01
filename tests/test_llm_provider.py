"""Tests for provider-specific LLM client configuration."""

import scripts.main as main


def test_deepseek_provider_uses_deepseek_key(monkeypatch):
    captured = {}

    def fake_client(api_key, base_url=None):
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        return object()

    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(main, "create_deepseek_client", fake_client)

    main.get_llm_client()

    assert captured["api_key"] == "sk-deepseek-test"
    assert "deepseek" in captured["base_url"]


def test_openai_provider_uses_openai_key(monkeypatch):
    captured = {}

    def fake_client(api_key):
        captured["api_key"] = api_key
        return object()

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(main, "create_openai_client", fake_client)

    main.get_llm_client()

    assert captured["api_key"] == "sk-openai-test"
