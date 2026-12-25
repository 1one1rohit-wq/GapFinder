"""Pure accounting helpers. Prices are optional USD per million token rates."""

from __future__ import annotations

import json
import math
import os


def estimate_cost(model: str, usage: dict) -> tuple[float | None, dict | None]:
    try:
        rate = json.loads(os.getenv("LLM_PRICING_JSON", "{}"))[model]
        prompt = float(rate["prompt_per_million"])
        completion = float(rate["completion_per_million"])
        if not all(math.isfinite(v) and v >= 0 for v in (prompt, completion)):
            return None, None
        if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
            return None, None
        cost = (int(usage["prompt_tokens"]) * prompt +
                int(usage["completion_tokens"]) * completion) / 1_000_000
        if not math.isfinite(cost) or cost < 0:
            return None, None
        return cost, {"prompt_per_million": prompt, "completion_per_million": completion}
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, None


def summarize_usage(entries: list[dict]) -> dict:
    costs = [e.get("estimated_cost_usd") for e in entries]
    return {
        "prompt_tokens": sum(int((e.get("usage") or {}).get("prompt_tokens") or 0) for e in entries),
        "completion_tokens": sum(int((e.get("usage") or {}).get("completion_tokens") or 0) for e in entries),
        "estimated_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
        "tiers": sorted({e["tier"] for e in entries if e.get("tier")}),
        "models": sorted({e["model"] for e in entries if e.get("model")}),
        "llm_calls": len(entries),
        "usage_complete": all((e.get("usage") or {}).get(key) is not None
                              for e in entries for key in ("prompt_tokens", "completion_tokens")),
    }


def stage_totals(entries: list[dict]) -> dict:
    """Sum disjoint attempt measurements, never previously aggregated totals."""
    costs = [e.get("estimated_cost_usd") for e in entries]
    return {
        "prompt_tokens": sum(e.get("prompt_tokens", e.get("tokens_in", 0)) for e in entries),
        "completion_tokens": sum(e.get("completion_tokens", e.get("tokens_out", 0)) for e in entries),
        "duration_s": round(sum(e.get("duration_s", 0) for e in entries), 3),
        "estimated_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
        "tiers": sorted({tier for e in entries for tier in e.get("tiers", [])}),
        "models": sorted({model for e in entries for model in e.get("models", [])}),
        "llm_calls": sum(e.get("llm_calls", 0) for e in entries),
        "usage_complete": all(e.get("usage_complete", True) for e in entries),
    }
