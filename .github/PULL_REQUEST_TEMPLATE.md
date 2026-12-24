## Summary
<!-- Describe what this PR changes and why. Link any related issue: Closes #123 -->

## Type of Change
- [ ] Bug fix (`fix/`)
- [ ] New feature (`feat/`)
- [ ] Documentation (`docs/`)
- [ ] Tests / CI (`test/` or `chore/`)

## Checklist
- [ ] `python -m pytest tests -q` passes locally with zero failures
- [ ] `ruff check --select E9,F63,F7,F82 .` passes with zero errors
- [ ] Added or updated unit tests for new behavior
- [ ] Preserved JSON output contracts in `templates/*.py` and `agent/specs.py` (if applicable)
- [ ] No `.env`, API keys, or temporary `outputs/` artifacts are included
