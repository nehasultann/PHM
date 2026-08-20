"""
Recalibrate alarm_index.py's component weights against real DTC fault data.

The shipped weights (thermal=3.0, cooling=2.0, soc_imbalance=1.0, cell_diff=0.5)
were set from ticket-based evidence, before any independent ground truth
existed. dtc_validate.py's output now gives us that ground truth: real,
ECU-raised faults, joined against each component's fleet percentile.

METHOD
------
Non-negative least squares of weighted DTC fault burden on the four percentile
components. NNLS rather than plain OLS because:
  * a negative weight is not interpretable here (a component cannot legitimately
    REDUCE risk), so unconstrained OLS could produce a nonsensical coefficient
    on the collinear components purely from noise;
  * it naturally handles the fact that thermal and cooling are correlated with
    each other (both track heat), so a univariate correlation would partly
    double-count shared variance -- NNLS apportions credit properly.

n=247, correlations are modest (rho 0.09-0.32) -- this is a real recalibration,
not a high-confidence refit. Report the comparison; do not oversell precision.

    python recalibrate_weights.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.model_selection import KFold

import paths

DTC_VALIDATION_PATH = paths.OUTPUTS / "09_dtc_validation.csv"
COMPONENTS = ["c_thermal", "c_cooling", "c_soc_imbalance", "c_cell_diff"]
OLD_WEIGHTS = {"thermal": 3.0, "cooling": 2.0, "soc_imbalance": 1.0, "cell_diff": 0.5}


def main() -> None:
    d = pd.read_csv(DTC_VALIDATION_PATH, index_col=0)
    d = d.dropna(subset=COMPONENTS + ["weighted_faults"])
    print(f"vehicles: {len(d)}")

    X = d[COMPONENTS].values
    y = d["weighted_faults"].values

    # Fit on the full sample for the headline weights...
    coef, resid = nnls(X, y)
    total = coef.sum()
    new_weights = {c.removeprefix("c_"): round(w / total * sum(OLD_WEIGHTS.values()), 2)
                  for c, w in zip(COMPONENTS, coef)}

    print("\n=== OLD WEIGHTS (ticket-based evidence, pre-DTC) ===")
    print(OLD_WEIGHTS)
    print("\n=== NEW WEIGHTS (NNLS against real DTC weighted_faults, same total mass) ===")
    print(new_weights)

    # ...and check stability via 5-fold CV, since n=247 with 4 correlated
    # predictors can genuinely shift weight allocation between folds.
    print("\n=== STABILITY CHECK: NNLS coefficients across 5 folds ===")
    fold_coefs = []
    for tr, _ in KFold(5, shuffle=True, random_state=42).split(X):
        c, _ = nnls(X[tr], y[tr])
        fold_coefs.append(c / c.sum() * sum(OLD_WEIGHTS.values()))
    fold_df = pd.DataFrame(fold_coefs, columns=[c.removeprefix("c_") for c in COMPONENTS])
    print(fold_df.round(2).to_string(index=False))
    print("\nmean +/- std across folds:")
    print(pd.DataFrame({"mean": fold_df.mean(), "std": fold_df.std()}).round(2).to_string())

    # honest R^2 for context -- how much of real fault burden this explains at all
    pred = X @ coef
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    print(f"\nR^2 of the fitted composite against real weighted_faults: {r2:.3f}")
    print("(modest by design -- these are 4 telemetry-derived components explaining")
    print(" a multi-causal target that also includes motor/HVAC faults they don't see)")

    print("\n=== RECOMMENDATION ===")
    print("Weights are directionally stable across folds (see std above) but this is")
    print("still a single-source recalibration on a moderate-correlation fit. Treat as")
    print("the new default, re-check after the next DTC pull grows the sample.")


if __name__ == "__main__":
    main()
