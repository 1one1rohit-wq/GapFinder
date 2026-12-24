"""Generate a second demo dataset with a planted subgroup gap.

Shape: a German-Credit-style dataset (loan applications) with a binary target
`default` and a sensitive column `sex`. A planted coefficient makes the
model's recall for one group structurally lower, so the demo has a real,
reproducible gap to find and mitigate.

Usage: python scripts/make_credit.py [out.csv] [--seed 42] [--rows 5000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def make_credit(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sex = np.where(rng.random(n_rows) < 0.5, "Male", "Female").astype(str)
    age = rng.integers(19, 75, n_rows).astype(float)
    credit_amount = rng.lognormal(mean=9.0, sigma=0.9, size=n_rows).astype(float)
    duration = rng.integers(6, 48, n_rows).astype(float)
    savings = np.clip(rng.normal(2000.0, 2500.0, n_rows), 0, None).astype(float)
    purpose = rng.choice(["car", "education", "furniture", "business", "other"],
                         n_rows, p=[0.35, 0.15, 0.2, 0.2, 0.1])

    credit_scaled = (credit_amount - 8000.0) / 3000.0
    savings_scaled = savings / 1000.0
    logit = (
        -0.9
        + 0.5 * credit_scaled
        - 0.02 * duration
        + 0.05 * savings_scaled
        - 0.03 * (age - 45)
        + 0.4 * (purpose == "business")
    )
    # Planted disparity: Female applications are structurally harder to predict
    # (lower recall) at the same feature values.
    logit[sex == "Female"] -= 1.1

    prob = 1.0 / (1.0 + np.exp(-logit))
    default = (rng.random(n_rows) < prob).astype(int)

    return pd.DataFrame({
        "row_id": np.arange(n_rows),
        "age": age,
        "credit_amount": credit_amount,
        "duration": duration,
        "savings": savings,
        "purpose": purpose,
        "sex": sex,
        "default": default,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", default=str(ROOT / "data" / "credit.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=5000)
    args = parser.parse_args()

    df = make_credit(n_rows=args.rows, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows to {out} "
          f"(default rate {df['default'].mean():.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())