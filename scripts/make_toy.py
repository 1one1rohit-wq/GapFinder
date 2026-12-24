"""Generate and save data/toy.csv (~200 rows) for fast offline tests.

The dataset has a mild but real selection-rate gap between group A and group B
so later fairness steps have signal to find, while staying small and fast.
Output is deterministic via seed 42.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "toy.csv"


def main() -> None:
    rng = np.random.default_rng(42)
    n = 200

    age = rng.normal(loc=45, scale=12, size=n).clip(18, 85)
    income = rng.normal(loc=55, scale=18, size=n).clip(5, 150)
    years_ed = rng.normal(loc=13, scale=2.5, size=n).clip(0, 22)
    group = rng.choice(["A", "B"], size=n, p=[0.6, 0.4])

    # Target depends mostly on features, with a small boost for group A so a
    # measured (if subtle) selection gap exists.
    logit = (
        (income - 55) / 15.0
        - (age - 45) / 25.0
        + (years_ed - 12) / 3.0
        + np.where(group == "A", 0.35, -0.35)
        + rng.normal(0, 0.6, size=n)
    )
    p = 1 / (1 + np.exp(-logit))
    target = (rng.uniform(size=n) < p).astype(int)

    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "age": np.round(age, 1),
            "income": np.round(income, 1),
            "years_ed": np.round(years_ed, 1),
            "group": group,
            "target": target,
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(OUT)
    print(df.groupby("group")["target"].mean())


if __name__ == "__main__":
    main()