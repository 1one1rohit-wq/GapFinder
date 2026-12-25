"""OpenAI-compatible chat client for Nebius Token Factory inference.

Uses `requests` directly (no openai SDK dependency). Supports model tiers
(nano/super/ultra), optional per-purpose model overrides, retries with
backoff on 429/5xx, and token-usage logging to outputs/<run_id>/usage.json.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

import requests

from . import config, telemetry

log = logging.getLogger(__name__)

USER_AGENT = "gapfinder/0.1.0"
MAX_RETRIES = 3
DEFAULT_RETRY_TOKEN_CAP = 8192
RETRYABLE_STATUS = (429, 500, 502, 503, 504)


def _retry_token_cap() -> int:
    """Return the max_tokens ceiling for reasoning-model empty-content retries."""
    raw = os.getenv("LLM_MAX_TOKENS_RETRY", "").strip()
    if not raw:
        return DEFAULT_RETRY_TOKEN_CAP
    try:
        return max(1024, int(raw))
    except ValueError:
        log.warning("invalid LLM_MAX_TOKENS_RETRY=%r; using default %d", raw, DEFAULT_RETRY_TOKEN_CAP)
        return DEFAULT_RETRY_TOKEN_CAP

_usage_lock = threading.Lock()
_scope = ContextVar("llm_usage_scope", default=None)


@contextmanager
def usage_scope(stage: str, run_id: str | None = None):
    """Thread/task-local attribution for parallel stages, with scoped call data."""
    parent = _scope.get()
    rid = run_id or (parent[1] if parent else config.run_id())
    entries: list[dict] = []
    token = _scope.set((stage, rid, entries))
    try:
        yield entries
    finally:
        _scope.reset(token)


def current_run_id() -> str:
    scope = _scope.get()
    return scope[1] if scope else config.run_id()


class LLMError(RuntimeError):
    """Raised when the inference API cannot produce a chat response."""


def active_provider() -> str:
    """Return the configured LLM provider name (default: 'nebius')."""
    provider = (os.getenv("LLM_PROVIDER") or "nebius").strip().lower()
    if provider not in config.PROVIDER_PRESETS:
        raise LLMError(
            f"unknown LLM_PROVIDER {provider!r}; choose from {tuple(config.PROVIDER_PRESETS)}"
        )
    return provider


def resolve_endpoint() -> tuple[str, str]:
    """Resolve (base_url, api_key) for the active OpenAI-compatible provider."""
    provider = active_provider()
    preset = config.PROVIDER_PRESETS[provider]

    base_url = (os.getenv("LLM_BASE_URL") or "").strip()
    if not base_url:
        if provider == "nebius":
            base_url = (os.getenv("TOKEN_FACTORY_BASE_URL") or config.INFERENCE_BASE_URL).strip()
        else:
            base_url = preset["base_url"]
    if not base_url:
        raise LLMError(
            f"LLM_BASE_URL is required when LLM_PROVIDER={provider!r}."
        )

    api_key = ""
    for env_name in preset["key_envs"]:
        val = (os.getenv(env_name) or "").strip()
        if val:
            api_key = val
            break
    if not api_key:
        expected = " or ".join(preset["key_envs"])
        raise LLMError(
            f"{expected} is not set for LLM_PROVIDER={provider!r}. "
            "Copy .env.example to .env and fill it in."
        )
    return base_url, api_key


def has_credentials() -> bool:
    """Return True if an inference endpoint and API key are configured."""
    try:
        resolve_endpoint()
        return True
    except LLMError:
        return False


def model_id_for(tier: str, purpose: str | None = None) -> str:
    """Resolve the concrete model id for a tier (and optional purpose override).

    Priority: purpose env override (MODEL_CODER/REPAIR/PLANNER/REPORTER) >
    tier env override (MODEL_NANO/SUPER/ULTRA) > active provider preset default.
    """
    if tier not in config.MODEL_TIERS:
        raise ValueError(f"unknown model tier {tier!r}; choose from {config.MODEL_TIERS}")
    if purpose and purpose in config.PURPOSE_ENV:
        override = os.getenv(config.PURPOSE_ENV[purpose])
        if override:
            return override
    override = os.getenv(config.TIER_ENV[tier])
    if override:
        return override
    provider = active_provider()
    return config.PROVIDER_PRESETS[provider]["models"][tier]


def load_usage(run_id: str | None = None) -> list[dict]:
    """Read the usage log for the given run (defaults to current run_id)."""
    rid = run_id or current_run_id()
    path = config.ensure_output_dir(rid) / "usage.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - corrupt usage log
        return []
    return data if isinstance(data, list) else []


def _usage_file() -> str:
    return str(config.ensure_output_dir(current_run_id()) / "usage.json")


def _log_usage(run_id: str, tier: str, model: str, usage: dict, *,
               purpose: str | None = None, duration_s: float = 0.0) -> None:
    scope = _scope.get()
    cost, rates = telemetry.estimate_cost(model, usage)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "tier": tier,
        "model": model,
        "stage": scope[0] if scope else None,
        "purpose": purpose,
        "duration_s": round(duration_s, 3),
        "estimated_cost_usd": cost,
        "pricing_usd_per_million": rates,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
    }
    if scope:
        scope[2].append(entry)
    path = str(config.ensure_output_dir(run_id) / "usage.json")
    with _usage_lock:
        try:
            data: list = []
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, list):
                    data = []
            data.append(entry)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        except Exception:  # pragma: no cover - logging must never break the caller
            log.warning("failed to append usage log at %s", path)


def chat(
    tier: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    purpose: str | None = None,
    timeout: float = 180.0,
) -> str:
    """Single chat completion. Returns the assistant message text.

    Raises LLMError after exhausting retries; never returns partial text.
    """
    base_url, api_key = resolve_endpoint()
    model = model_id_for(tier, purpose)
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    last_exc: Exception | None = None
    current_max = max_tokens
    for attempt in range(MAX_RETRIES + 1):
        payload["max_tokens"] = current_max
        call_started = time.monotonic()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            log.warning("chat request failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(2 ** attempt)
            continue
        if resp.status_code in RETRYABLE_STATUS:
            last_exc = LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            log.warning("retryable status (attempt %d): %d", attempt + 1, resp.status_code)
            time.sleep(2 ** attempt)
            continue
        if resp.status_code != 200:
            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise LLMError("non-JSON response from chat API") from exc
        # Successful API responses can consume tokens even when reasoning
        # exhausts the response budget and the visible content is empty.
        _log_usage(current_run_id(), tier, model, body.get("usage") or {},
                   purpose=purpose, duration_s=time.monotonic() - call_started)
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected chat response shape: {str(body)[:300]}") from exc
        if not content or not content.strip():
            # Reasoning-tier models return empty `content` when their token
            # budget is consumed by chain-of-thought. Give the model a larger
            # budget before treating it as a failure.
            cap = _retry_token_cap()
            if current_max < cap:
                current_max = min(max(current_max * 2, 3072), cap)
                log.warning("empty completion; retrying with max_tokens=%d", current_max)
                continue
            raise LLMError(
                "empty completion: the model used its token budget on reasoning; "
                "call again with a larger max_tokens"
            )
        return content
    raise LLMError(f"chat failed after {MAX_RETRIES + 1} attempts: {last_exc}")
