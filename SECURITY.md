# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in GapFinder (such as a sandbox escape, static safety-check bypass in `agent/code_utils.py`, or unintended data exposure), please **do not open a public GitHub issue**.

Instead, report it privately using GitHub's **Security Advisories** ("Report a vulnerability" under the repository's **Security** tab) or contact the maintainer directly. Please include:

- A clear description of the vulnerability and its potential impact
- Steps to reproduce or a minimal proof-of-concept script
- The affected files, versions, or environment configuration (`SANDBOX_MODE=local` vs `remote`)

We aim to acknowledge reports within 48 hours and provide a fix or mitigation plan as quickly as possible.

## Sandbox Isolation Guarantees

GapFinder executes LLM-generated Python scripts inside an isolated execution boundary:

1. **Static AST & Safety Checks (`agent/code_utils.py`):** Before any generated or repaired script runs, it is parsed and checked to reject network access (`socket`, `urllib`, `requests`, `http`), process spawning (`subprocess`, `os.system`, `os.popen`), dynamic code execution (`eval`, `exec`, `__import__`), and filesystem writes outside `/outputs`.
2. **Remote & Docker Sandbox Isolation (`agent/sandbox.py`):** When `SANDBOX_MODE=remote` (Contree / Nebius Token Factory Sandboxes), code runs inside an ephemeral container with `networking.enabled: false`. When `SANDBOX_MODE=docker`, code runs in a local Docker container with `--network=none`, `--read-only` rootfs, `--cap-drop=ALL`, CPU/memory/PID limits, and read-only `/data` and `/app` mounts.
3. **Local Sandbox Mode (`SANDBOX_MODE=local`):** Intended for offline development, testing, and deterministic template execution in a temporary directory. For untrusted LLM-generated code in production, always use `SANDBOX_MODE=remote` (or an isolated container).

## Data Privacy Policy

- **No raw data rows sent to LLMs:** Only column names, data types, and aggregate summary statistics (`profile.json`, `group_metrics.json`, etc.) are included in prompts sent to inference endpoints.
- **No committed secrets:** API keys (`NEBIUS_API_KEY`, `NEBIUS_PROJECT_ID`) are read exclusively from environment variables or a gitignored `.env` file.
- **Deterministic number verification:** `reporting/number_validator.py` verifies every numeric claim in generated reports against sandbox-produced JSON files so fabricated metrics cannot reach users.
