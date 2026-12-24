"""Property-based invariant tests (Hypothesis) for group_metrics and mitigate."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

BASE = Path(__file__).resolve().parent.parent


def _load(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, BASE / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GM = _load("templates/group_metrics.py", "group_metrics_prop")
MIT = _load("templates/mitigate.py", "mitigate_prop")


@st.composite
def prediction_frames(draw):
    n = draw(st.integers(min_value=6, max_value=120))
    y_true = draw(st.lists(st.integers(min_value=0, max_value=1), min_size=n, max_size=n))
    y_pred = draw(st.lists(st.integers(min_value=0, max_value=1), min_size=n, max_size=n))
    y_prob = draw(
        st.lists(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            min_size=n,
            max_size=n,
        )
    )
    groups = draw(
        st.lists(st.sampled_from(["A", "B", "C"]), min_size=n, max_size=n)
    )
    return pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "group": groups,
            "row_id": [str(i) for i in range(n)],
        }
    )


class TestGroupMetricsInvariants:
    @settings(max_examples=75, deadline=None)
    @given(preds=prediction_frames(), min_n=st.integers(min_value=5, max_value=40))
    def test_group_metrics_bounds_and_json_safety(self, preds: pd.DataFrame, min_n: int):
        res = GM.compute_group_metrics(preds, min_n=min_n)

        # Strict JSON serializability (no NaN or Infinity anywhere)
        dumped = json.dumps(res, allow_nan=False)
        assert "NaN" not in dumped and "Infinity" not in dumped

        # Group counts sum to total rows
        assert sum(m["n"] for m in res["groups"].values()) == len(preds)

        # Every non-null metric lies in [0, 1]
        for g_metrics in res["groups"].values():
            for key in ("accuracy", "recall", "precision", "fpr", "selection_rate"):
                val = g_metrics[key]
                if val is not None:
                    assert math.isfinite(val)
                    assert 0.0 <= val <= 1.0

        # Every non-null gap lies in [0, 1], and worse != better when gap > 0
        for g_info in res["gaps"].values():
            gap = g_info["gap"]
            if gap is not None:
                assert 0.0 <= gap <= 1.0
                if gap > 0.0:
                    assert g_info["worse_group"] != g_info["better_group"]

        # unreliable_group warning iff at least one group has n < min_n
        has_small = any(m["n"] < min_n for m in res["groups"].values())
        warned_small = any("unreliable_group" in w for w in res["warnings"])
        assert has_small == warned_small


class TestMitigateInvariants:
    @settings(max_examples=75, deadline=None)
    @given(
        pairs=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=1),
                st.sampled_from(["A", "B"]),
            ),
            min_size=8,
            max_size=120,
        )
    )
    def test_reweighting_weights_invariants(self, pairs):
        y = np.array([p[0] for p in pairs], dtype=int)
        g = np.array([p[1] for p in pairs])
        w = MIT.compute_weights(y, g)

        assert w.shape == (len(pairs),)
        assert np.isfinite(w).all()
        assert (w >= 0.0).all()

        # When every (group, label) cell is populated, sum(w) == len(y)
        all_cells_present = all(
            ((g == grp) & (y == lbl)).any()
            for grp in ("A", "B")
            for lbl in (0, 1)
        )
        if all_cells_present:
            assert np.isclose(w.sum(), float(len(y)), atol=1e-6)

    @settings(max_examples=75, deadline=None)
    @given(
        acc_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        acc_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        gap_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        gap_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        primary=st.sampled_from(["equal_opportunity", "demographic_parity", "fpr_difference"]),
    )
    def test_verdict_invariants(self, acc_b, acc_a, gap_b, gap_a, primary):
        before = {
            "accuracy": acc_b,
            "equal_opportunity": gap_b,
            "demographic_parity": gap_b,
            "fpr_difference": gap_b,
        }
        after = {
            "accuracy": acc_a,
            "equal_opportunity": gap_a,
            "demographic_parity": gap_a,
            "fpr_difference": gap_a,
        }
        verdict = MIT.verdict_for(before, after, primary)
        assert verdict in ("improved", "mixed", "no_improvement")
        if gap_b <= 0.0 or gap_a >= gap_b:
            assert verdict == "no_improvement"
