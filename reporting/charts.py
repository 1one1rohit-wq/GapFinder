"""Charts for the report: per-group recall/FPR and mitigation before/after.

Both are saved as phone-readable PNGs (no legend overflow, readable tick
labels, generous figure size). Pure matplotlib; deterministic.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACCENT = "#c44e52"
BLUE = "#4c78a8"
GREEN = "#54a24b"
GREY = "#9a9a9a"


def group_metrics_chart(group_metrics: dict, path: str) -> None:
    """Bar chart of recall and FPR by group. `group_metrics` is the parsed
    group_metrics.json."""
    groups = group_metrics.get("groups") or {}
    labels = list(groups.keys())
    if not labels:
        raise ValueError("no groups to chart")
    recall = [groups[g]["recall"] for g in labels]
    fpr = [groups[g]["fpr"] for g in labels]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=110)
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], recall, width=0.38, color=BLUE, label="Recall (TPR)")
    ax.bar([i + 0.19 for i in x], fpr, width=0.38, color=ACCENT, label="False-positive rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rate")
    ax.set_title("Model performance by group")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def before_after_chart(mitigation_results: dict, path: str) -> None:
    """Bar chart of the three gap sizes before vs after mitigation."""
    before = mitigation_results.get("before") or {}
    after = mitigation_results.get("after") or {}
    gaps = ["equal_opportunity", "demographic_parity", "fpr_difference"]
    b = [before.get(g) for g in gaps]
    a = [after.get(g) for g in gaps]
    labels = [g.replace("_", " ").title() for g in gaps]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=110)
    x = range(len(gaps))
    ax.bar([i - 0.19 for i in x], [v if v is not None else 0 for v in b], width=0.38,
           color=GREY, label="Before")
    ax.bar([i + 0.19 for i in x], [v if v is not None else 0 for v in a], width=0.38,
           color=GREEN, label="After")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Gap size")
    ax.set_title(f"Mitigation before vs after ({mitigation_results.get('method', '?')})")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
