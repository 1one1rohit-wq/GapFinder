"""Tests for reasoning-model token retry ceiling and wide-schema compaction."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent import coder, llm, planner


class TestReasoningTokenRetry:
    def test_retries_past_5120_up_to_env_cap(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MAX_TOKENS_RETRY", "10240")
        monkeypatch.setenv("GAPFINDER_RUN_ID", "test_llm_retry")

        seen_budgets: list[int] = []

        def fake_post(url, headers=None, json=None, timeout=None):
            seen_budgets.append(json["max_tokens"])
            resp = MagicMock()
            resp.status_code = 200
            if json["max_tokens"] < 8192:
                resp.json.return_value = {
                    "choices": [{"message": {"content": ""}}],
                    "usage": {},
                }
            else:
                resp.json.return_value = {
                    "choices": [{"message": {"content": "print('ok')"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            return resp

        monkeypatch.setattr(llm.requests, "post", fake_post)
        out = llm.chat("super", "sys", "usr", max_tokens=2048)
        assert out == "print('ok')"
        assert seen_budgets == [2048, 4096, 8192]

    def test_invalid_retry_cap_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("LLM_MAX_TOKENS_RETRY", "not-an-int")
        assert llm._retry_token_cap() == llm.DEFAULT_RETRY_TOKEN_CAP

    def test_exhausted_cap_raises_llm_error(self, monkeypatch):
        monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MAX_TOKENS_RETRY", "4096")

        def fake_post(url, headers=None, json=None, timeout=None):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "   "}}]}
            return resp

        monkeypatch.setattr(llm.requests, "post", fake_post)
        with pytest.raises(llm.LLMError, match="token budget"):
            llm.chat("super", "sys", "usr", max_tokens=2048)


class TestWideSchemaCompaction:
    def test_coder_format_schema_compacts_wide_schemas(self):
        schema = {f"feat_{i}": "float64" for i in range(150)}
        schema["income"] = "object"
        schema["sex"] = "object"
        formatted = coder.format_schema(
            schema, max_cols=20, priority_cols={"income", "sex"}
        )
        lines = formatted.splitlines()
        assert len(lines) == 21  # 20 shown + 1 summary line
        assert "income: object" in formatted
        assert "sex: object" in formatted
        assert "plus 132 more columns" in lines[-1]

    def test_planner_prompt_compacts_wide_columns(self):
        cols = {f"c_{i}": "int64" for i in range(120)}
        cols["target"] = "int64"
        cols["group"] = "object"
        profile = {"columns": cols, "target_counts": {"0": 50, "1": 50}, "group_counts": {"A": 50, "B": 50}}
        cfg = {"target_col": "target", "sensitive_col": "group", "exclude_columns": []}
        prompt = planner._planner_prompt(profile, cfg)
        assert "columns_omitted" in prompt
        assert '"target": "int64"' in prompt
        assert '"group": "object"' in prompt
