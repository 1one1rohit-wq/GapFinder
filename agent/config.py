"""Central configuration: environment loading and resolved settings.

All credentials come from environment variables (loaded from `.env`).
No secret is ever written to code, logs, or git.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is in requirements
    load_dotenv = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = ROOT / "outputs"
DATA_DIR = ROOT / "data"

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

INFERENCE_BASE_URL = os.getenv(
    "TOKEN_FACTORY_BASE_URL", "https://api.tokenfactory.nebius.com/v1"
)

SANDBOX_BASE_URL = os.getenv(
    "SANDBOX_BASE_URL", "https://api.tokenfactory.nebius.com/sandboxes/v1"
)

SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "tag:gapfinder/ml:3.11")

MODEL_TIERS = ("nano", "super", "ultra")
DEFAULT_MODELS = {
    "nano": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
    "super": "nvidia/nemotron-3-super-120b-a12b",
    "ultra": "nvidia/Nemotron-3-Ultra-550b-a55b",
}
TIER_ENV = {"nano": "MODEL_NANO", "super": "MODEL_SUPER", "ultra": "MODEL_ULTRA"}
PURPOSE_ENV = {
    "coder": "MODEL_CODER",
    "repair": "MODEL_REPAIR",
    "planner": "MODEL_PLANNER",
    "reporter": "MODEL_REPORTER",
}

PROVIDER_PRESETS = {
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "key_envs": ("NEBIUS_API_KEY", "LLM_API_KEY"),
        "models": DEFAULT_MODELS,
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_envs": ("LLM_API_KEY", "OPENAI_API_KEY"),
        "models": {
            "nano": "gpt-4o-mini",
            "super": "gpt-4o",
            "ultra": "gpt-4o",
        },
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_envs": ("LLM_API_KEY", "GROQ_API_KEY"),
        "models": {
            "nano": "llama-3.1-8b-instant",
            "super": "llama-3.3-70b-versatile",
            "ultra": "llama-3.3-70b-versatile",
        },
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_envs": ("LLM_API_KEY", "OPENROUTER_API_KEY"),
        "models": {
            "nano": "meta-llama/llama-3.1-8b-instruct",
            "super": "meta-llama/llama-3.3-70b-instruct",
            "ultra": "anthropic/claude-3.5-sonnet",
        },
    },
    "custom": {
        "base_url": "",
        "key_envs": ("LLM_API_KEY", "OPENAI_API_KEY", "NEBIUS_API_KEY"),
        "models": DEFAULT_MODELS,
    },
}


def ensure_output_dir(run_id: str = "dev") -> Path:
    """Create and return outputs/<run_id>."""
    d = OUTPUTS_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_id() -> str:
    return os.getenv("GAPFINDER_RUN_ID", "dev").strip() or "dev"