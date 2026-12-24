"""Tests for provider-agnostic OpenAI-compatible & Groq/OpenRouter adapter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent import llm


class TestProviderPresets:
    @pytest.fixture(autouse=True)
    def _clear_model_overrides(self, monkeypatch):
        for var in (
            "MODEL_NANO",
            "MODEL_SUPER",
            "MODEL_ULTRA",
            "MODEL_CODER",
            "MODEL_REPAIR",
            "MODEL_PLANNER",
            "MODEL_REPORTER",
            "LLM_BASE_URL",
            "LLM_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_default_nebius_provider(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        monkeypatch.setenv("NEBIUS_API_KEY", "neb-key")
        url, key = llm.resolve_endpoint()
        assert "nebius.com" in url
        assert key == "neb-key"
        assert "Nemotron" in llm.model_id_for("nano")

    def test_openai_provider(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
        url, key = llm.resolve_endpoint()
        assert url == "https://api.openai.com/v1"
        assert key == "sk-openai"
        assert llm.model_id_for("nano") == "gpt-4o-mini"
        assert llm.model_id_for("super") == "gpt-4o"

    def test_groq_provider_and_has_credentials(self, monkeypatch):
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        url, key = llm.resolve_endpoint()
        assert url == "https://api.groq.com/openai/v1"
        assert key == "gsk-test"
        assert llm.has_credentials() is True
        assert "llama" in llm.model_id_for("super").lower()

    def test_openrouter_provider(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openrouter")
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
        url, key = llm.resolve_endpoint()
        assert url == "https://openrouter.ai/api/v1"
        assert key == "or-test"

    def test_custom_provider_requires_base_url_and_routes_chat(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "custom")
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        monkeypatch.setenv("LLM_API_KEY", "local-key")
        with pytest.raises(llm.LLMError, match="LLM_BASE_URL"):
            llm.resolve_endpoint()

        monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        seen: dict = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            seen["url"] = url
            seen["auth"] = headers["Authorization"]
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            return resp

        monkeypatch.setattr(llm.requests, "post", fake_post)
        assert llm.chat("nano", "sys", "usr") == "ok"
        assert seen["url"] == "http://127.0.0.1:11434/v1/chat/completions"
        assert seen["auth"] == "Bearer local-key"

    def test_unknown_provider_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "nonexistent")
        with pytest.raises(llm.LLMError, match="unknown LLM_PROVIDER"):
            llm.active_provider()
        assert llm.has_credentials() is False
