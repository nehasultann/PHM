"""
Forward-looking prediction of REAL DTC fault burden -- the first model in this
project trained against ground truth independent of our own telemetry
thresholds and independent of the maintenance-ticket reporting process.

WHY THIS IS DIFFERENT FROM EVERY EARLIER ATTEMPT
--------------------------------------------------
    vehicle_risk.py       target = human maintenance tickets (sparse, biased,
                                    collapsed in July)
    alarm_propensity.py   target = OUR OWN threshold rules on OUR OWN
                                    telemetry (dense, but the features and
                                    label are two views of the same signal)
    dtc_propensity.py     target = faults the vehicle's own ECU actually
                                    raised (dtc_summary.csv). Not derived from
                                    our features, not dependent on a human
                                    filing a ticket.

FORWARD-LOOKING BY CONSTRUCTION
--------------------------------
DTC data only exists from 2026-05-30 onward. Telemetry runs 2026-02-05 onward.
So features are built from Feb-May (BEFORE any DTC data exists at all) and the
target is real fault burden across the full DTC window, June-August. There is
no possible leakage path from target back into features -- they do not even
overlap in time.

    python dtc_propensity.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

import lightgbm as lgb

import paths
import vehicle_risk as vr

FEATURE_START, FEATURE_END = "2026-02-05", "2026-05-29"    # strictly before DTC data exists
DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
SEVERITY_WEIGHT = {"Critical": 5.0, "High": 2.0, "Medium": 1.0}


def dtc_target() -> pd.DataFrame:
    dtc = pd.read_csv(DTC_PATH)
    dtc["weight"] = dtc.severity.map(SEVERITY_WEIGHT).fillna(1.0)
    out = dtc.groupby("vehicle_number").agg(
        n_faults=("dtc_code", "size"),
        weighted_faults=("weight", "sum"),
        n_critical=("severity", lambda s: (s == "Critical").sum()),
    )
    out.index.name = "veh"
    return out


def main() -> None:
    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    X = vr.vehicle_features(daily, FEATURE_START, FEATURE_END)
    Y = dtc_target()

    d = X.join(Y, how="inner")
    print(f"FEATURE window: {FEATURE_START} -> {FEATURE_END}  (strictly pre-DTC-data)")
    print(f"TARGET: real DTC fault burden, full window in {DTC_PATH.name}")
    print(f"vehicles: {len(d)}")
    print(f"weighted_faults: mean {d.weighted_faults.mean():.2f}, "
          f"median {d.weighted_faults.median():.2f}, max {d.weighted_faults.max():.0f}\n")

    y = d["weighted_faults"].values
    feats = [c for c in X.columns
             if d[c].notna().mean() > 0.6 and d[c].nunique() > 3
             and not c.startswith(("days_observed", "hours_logged"))]
    Xm = d[feats].fillna(d[feats].median())

    oof = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=42).split(Xm):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                              min_child_samples=25, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0,
                              random_state=42, verbose=-1)
        m.fit(Xm.iloc[tr], y[tr])
        oof[te] = m.predict(Xm.iloc[te])

    rows = []
    for name, s in [
        ("A. Physics (Arrhenius dose, unfitted)", d["arr_dose_rate_mean"].fillna(0).values),
        ("B. Ambient-adjusted temp excess", d.get("tmax_excess_mean", pd.Series(0, index=d.index)).fillna(0).values),
        ("C. LightGBM (out-of-fold)", oof),
    ]:
        rho, p = spearmanr(s, y)
        order = np.argsort(-s)
        top20 = y[order[:20]]
        yb = (y > np.median(y)).astype(int)
        auc = roc_auc_score(yb, s) if len(set(yb)) > 1 else np.nan
        rows.append({"model": name, "spearman": round(rho, 3), "p": f"{p:.1e}",
                     "AUC_above_median": round(auc, 3),
                     "top20_mean": round(top20.mean(), 2),
                     "lift@20": round(top20.mean() / max(y.mean(), 1e-9), 2)})
    res = pd.DataFrame(rows)
    print("=== FORWARD PREDICTION OF REAL DTC FAULT BURDEN ===")
    print(res.to_string(index=False))
    print(f"\nfleet mean weighted_faults: {y.mean():.2f}")

    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                          min_child_samples=25, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.6, reg_lambda=5.0,
                          random_state=42, verbose=-1).fit(Xm, y)
    imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
    print("\n=== TOP 12 FEATURES (Feb-May telemetry predicting Jun-Aug real faults) ===")
    for k, v in imp.head(12).items():
        print(f"  {v:>5}  {k}")

    d["dtc_risk_score"] = oof
    d["rank"] = d.dtc_risk_score.rank(ascending=False).astype(int)
    out = paths.OUTPUTS / "10_dtc_propensity_ranking.csv"
    d.sort_values("dtc_risk_score", ascending=False)[
        ["rank", "dtc_risk_score", "weighted_faults", "n_faults", "n_critical",
         "arr_dose_rate_mean", "tmax_excess_mean"]
    ].round(3).to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
