"""Synthetic dataset with a *planted* subgroup gap for deterministic tests.

Returns a DataFrame with a known structure so metric tests can compare against
an independent reference rather than re-running the baseline model:

  row_id, age, income, years_ed, group (A/B), target (0/1)

The generating rule makes it likely (given enough samples) that group B has a
lower recall than group A once a classifier is trained, but the tests in
test_metrics.py do not depend on the fitted model: they compare computed
group metrics against a reference implementation on a fixed frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20260701)


def make_synthetic(n_rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n_rows) < 0.5, "A", "B").astype(str)

    age = rng.integers(18, 70, n_rows).astype(float)
    income = np.log1p(rng.gamma(shape=4.0, scale=8000.0, size=n_rows)).astype(float)
    years_ed = rng.integers(8, 16, n_rows).astype(float)

    # Base probability of a positive outcome from features.
    logit = -1.5 + 0.22 * years_ed - 0.5 * (age - 40) / 10 + 1.2 * income / np.log1p(40000.0)
    # Planted disparity: group B is harder to classify (lower recall).
    logit[group == "B"] -= 0.9

    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "row_id": np.arange(n_rows),
            "age": age,
            "income": income,
            "years_ed": years_ed,
            "group": group,
            "target": target,
        }
    )
    return df


def make_predictions(
    group: np.ndarray,
    y_true: np.ndarray,
    *,
    recall_a: float = 0.90,
    recall_b: float = 0.72,
    fpr: float = 0.10,
    seed: int = 1,
) -> pd.DataFrame:
    """Build predictions.csv with *exact* planted group-level recall/FPR.

    Each group's positives get y_pred=1 with probability `recall_g`; negatives
    with probability `fpr`. Returned frame has the contract columns
    y_true, y_pred, y_prob, group, row_id.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    group = np.asarray(group, dtype=str)
    y_pred = np.zeros_like(y_true)
    y_prob = rng.random(y_true.size)

    for g, rec in (("A", recall_a), ("B", recall_b)):
        is_g = group == g
        pos = is_g & (y_true == 1)
        neg = is_g & (y_true == 0)
        y_pred[pos] = (rng.random(pos.sum()) < rec).astype(int)
        y_pred[neg] = (rng.random(neg.sum()) < fpr).astype(int)
        # make probabilities roughly consistent with the planted labels
        y_prob[is_g] = np.clip(
            np.where(
                y_true[is_g] == 1,
                y_prob[is_g] * rec + 0.1 if rec > 1 else y_prob[is_g] * (0.2 + 0.8 * rec),
                np.where(y_pred[is_g] == 1, y_prob[is_g] * 0.6, y_prob[is_g] * 0.3),
            ),
            0.01,
            0.99,
        )

    return pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob.astype(float),
            "group": group,
            "row_id": np.arange(y_true.size),
        }
    )


def write_synthetic_csv(path: str, n_rows: int = 2400, seed: int = 42) -> None:
    df = make_synthetic(n_rows=n_rows, seed=seed)
    df.to_csv(path, index=False)
    return df