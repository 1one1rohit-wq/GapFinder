# Project Governance

## Maintainer Roles

- **Lead Maintainer:** Kanishk Singh ([@kanishkksinghh](https://github.com/kanishkksinghh)) — overall architecture, release management, security advisories, and final merge approval.
- **Contributors:** Community members who submit pull requests, bug reports, tests, or documentation improvements.

## Decision-Making Process

GapFinder follows a lightweight consensus model:

1. **Small fixes & docs:** Reviewed by a maintainer and merged once CI (`pytest` and `ruff`) passes.
2. **Schema or `StepSpec` changes:** Any change affecting `agent/specs.py`, `templates/*.py` output contracts, or `reporting/number_validator.py` should be discussed in a GitHub Issue first to ensure backward compatibility with Mode A, Mode B, and the deterministic report validator.
3. **New ML metrics or mitigations:** Must include deterministic unit tests (verified against a reference implementation such as `scikit-learn` where applicable) and honest reporting of accuracy/fairness trade-offs.

## Becoming a Maintainer

Active contributors who consistently submit high-quality pull requests, review issues, and uphold the [Code of Conduct](CODE_OF_CONDUCT.md) may be invited by the Lead Maintainer to join as repository maintainers.
