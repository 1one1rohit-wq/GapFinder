# Future Work (out of MVP scope — do not build during the hackathon)

Ideas logged while building the MVP. See `docs/09-risks-and-cuts.md` for the
cut order if the deadline compresses.

- Multiple mitigations (post-processing calibration, threshold per group with UI sliders).
- Per-group SHAP (top 5 features per group, cross-group importance diff).
- Multi-class and regression targets.
- Cost-aware fair-mitigation selection (pick method that minimizes accuracy cost).
- Live model registry integration (audit deployed models by endpoint instead of CSV).
- CLI mode for scripted runs and CI gates (fail a PR when a new HIGH gap appears).
- Causal analysis (disentangling proxy features from actual drivers).
- Streaming datasets and larger-than-memory files.
- Threshold-adjustment growth into a first-class mitigation in Mode A.