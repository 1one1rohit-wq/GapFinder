# Support

Need help running GapFinder, interpreting an audit report, or setting up a live sandbox?

## Where to Ask

- **Bug Reports:** Open a [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) on GitHub Issues with your Python version, OS, `SANDBOX_MODE`, and full traceback.
- **Feature Requests & Roadmap Ideas:** Open a [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) on GitHub Issues.
- **Questions & Usage Help:** Check the documentation in [`docs/`](docs/) first—especially:
  - [`docs/00-workflow.md`](docs/00-workflow.md) — End-to-end architecture
  - [`docs/01-setup.md`](docs/01-setup.md) — Environment and dependency setup
  - [`docs/10-input-modes.md`](docs/10-input-modes.md) — Mode A vs Mode B guide
  - [`docs/platform-notes.md`](docs/platform-notes.md) — Nebius Token Factory & Contree sandbox notes

## Common Quick Fixes

- **`NEBIUS_API_KEY is not set`:** Run offline with `SANDBOX_MODE=local` (PowerShell: `$env:SANDBOX_MODE="local"`), or copy `.env.example` to `.env` and add your credentials.
- **Fast UI preview:** Set `DEMO_MODE=1` and launch `python scripts/run_ui.py` to inspect pre-computed audit artifacts immediately.
