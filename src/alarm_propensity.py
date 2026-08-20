"""
Alarm-burden propensity: predict FUTURE alarm behaviour from PAST telemetry.

WHY THIS TARGET
---------------
Auto-generated interventions and DTCs describe what the vehicle actually did.
A pack that sat above 41 C for 175 minutes did that -- it is a factual
observation, not an opinion, and unlike a human ticket it does not depend on
whether an inspector was on shift. That makes alarm burden a better propensity
label than the maintenance log:

    human tickets : 70-110 events, collapsed in July when reporting wound down
    alarm burden  : every vehicle-day scored, 182 days, no reporting bias

THE CIRCULARITY BOUNDARY -- read before changing the windows
------------------------------------------------------------
Alarm status IS a deterministic function of telemetry. So:

    SAME window  (features and alarms from the same days)  -> circular.
        The model relearns `if tmax > 41` and scores ~0.99. Worthless.

    FORWARD window (features from period 1, alarms from period 2) -> valid.
        "Given how this vehicle behaved in Feb-Apr, will it run hot in May-Jun?"
        That is genuine forecasting: vehicle state persists, but nothing in the
        period-1 features mechanically determines a period-2 threshold crossing.

This module enforces the forward split. FEATURE_END < TARGET_START, always.

A persistence baseline is included and is the one that matters: "this vehicle
alarmed a lot last period, so it will alarm a lot next period" is a trivially
available prediction. Any model must beat it to be worth anything.

    python alarm_propensity.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
import lightgbm as lgb

import paths
import vehicle_risk as vr

# Disjoint by construction.
FEATURE_START, FEATURE_END = "2026-02-05", "2026-05-15"
TARGET_START, TARGET_END = "2026-05-16", "2026-08-05"
MIN_DAYS = 20

# Rule thresholds, taken verbatim from the auto-generated ticket text:
#   "max temperature 41.0C (SEVERE, 175.2 min above threshold)"
#   "pack C diff 0.210V (threshold 0.05V, 10.6 min in high-diff state)"
ALARM_MIN_PER_DAY = 10.0     # minutes above threshold before a day counts as an alarm day

WEIGHTS = {"thermal": 3.0, "cell_diff": 1.0, "soc_imb": 1.0}


def alarm_burden(daily: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Per-vehicle alarm burden over a period, reconstructed from the rules."""
    w = daily[(daily.day >= start) & (daily.day <= end)].copy()

    w["alarm_thermal"] = (w["min_t41"] >= ALARM_MIN_PER_DAY).astype(int)
    w["alarm_cell_diff"] = (w["min_cd05"] >= ALARM_MIN_PER_DAY).astype(int)
    w["alarm_soc_imb"] = (w["min_soc10"] >= ALARM_MIN_PER_DAY).astype(int)

    g = w.groupby("veh")
    out = pd.DataFrame({
        "days_in_target": g.size(),
        "alarm_days_thermal": g.alarm_thermal.sum(),
        "alarm_days_cell": g.alarm_cell_diff.sum(),
        "alarm_days_soc": g.alarm_soc_imb.sum(),
        "minutes_over_41": g.min_t41.sum(),
    })
    # rate, so a vehicle observed for 40 days is comparable to one observed for 80
    for c in ("thermal", "cell", "soc"):
        out[f"rate_{c}"] = out[f"alarm_days_{c}"] / out.days_in_target
    out["alarm_burden"] = (WEIGHTS["thermal"] * out.rate_thermal
                           + WEIGHTS["cell_diff"] * out.rate_cell
                           + WEIGHTS["soc_imb"] * out.rate_soc)
    return out[out.days_in_target >= 15]


def main() -> None:
    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = MIN_DAYS

    X = vr.vehicle_features(daily, FEATURE_START, FEATURE_END)
    Y = alarm_burden(daily, TARGET_START, TARGET_END)
    d = X.join(Y, how="inner")

    print(f"FEATURE {FEATURE_START} -> {FEATURE_END}")
    print(f"TARGET  {TARGET_START} -> {TARGET_END}   (disjoint, forward-looking)")
    print(f"vehicles: {len(d)}\n")
    print("target distribution (alarm_burden):")
    print(d.alarm_burden.describe(percentiles=[.25, .5, .75, .9]).round(3).to_string())
    print(f"\nvehicles with any thermal alarm day: {(d.alarm_days_thermal > 0).sum()} "
          f"({(d.alarm_days_thermal > 0).mean()*100:.0f}%)")
    print(f"median thermal alarm days: {d.alarm_days_thermal.median():.0f} "
          f"of {d.days_in_target.median():.0f} observed")

    y = d["alarm_burden"].values

    # --- persistence baseline: past alarm burden predicts future alarm burden ---
    past = alarm_burden(daily, FEATURE_START, FEATURE_END)
    d = d.join(past[["alarm_burden"]].rename(columns={"alarm_burden": "past_burden"}))
    d["past_burden"] = d["past_burden"].fillna(d["past_burden"].median())

    feats = [c for c in X.columns
             if d[c].notna().mean() > 0.6 and d[c].nunique() > 3
             and not c.startswith(("days_observed", "hours_logged"))]
    Xm = d[feats].fillna(d[feats].median())

    oof = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=42).split(Xm):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                              min_child_samples=25, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=5.0,
                              random_state=42, verbose=-1)
        m.fit(Xm.iloc[tr], y[tr])
        oof[te] = m.predict(Xm.iloc[te])

    rows = []
    for name, s in [
        ("A. Persistence (past alarm burden)", d["past_burden"].values),
        ("B. Physics (Arrhenius dose, unfitted)", d["arr_dose_rate_mean"].fillna(0).values),
        ("C. Ambient-adjusted temp excess", d["tmax_excess_mean"].fillna(0).values),
        ("D. LightGBM (out-of-fold)", oof),
    ]:
        rho, p = spearmanr(s, y)
        order = np.argsort(-s)
        rows.append({"model": name, "spearman": round(rho, 3), "p": f"{p:.1e}",
                     "top20_burden": round(y[order[:20]].mean(), 3),
                     "lift": round(y[order[:20]].mean() / max(y.mean(), 1e-9), 2)})
    res = pd.DataFrame(rows)
    print("\n=== FORWARD PREDICTION OF ALARM BURDEN ===")
    print(res.to_string(index=False))
    print(f"\nfleet mean alarm_burden: {y.mean():.3f}")
    print("\nPersistence is the bar. A model that cannot beat 'it alarmed before,")
    print("so it will alarm again' is not adding information.")

    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                          min_child_samples=25, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=5.0,
                          random_state=42, verbose=-1).fit(Xm, y)
    imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
    print("\n=== TOP 12 FEATURES ===")
    for k, v in imp.head(12).items():
        print(f"  {v:>5}  {k}")

    d["alarm_risk"] = oof
    d["rank"] = d.alarm_risk.rank(ascending=False).astype(int)
    d.sort_values("alarm_risk", ascending=False)[
        ["rank", "alarm_risk", "alarm_burden", "alarm_days_thermal", "days_in_target",
         "minutes_over_41", "arr_dose_rate_mean", "tmax_excess_mean"]
    ].round(3).to_csv(paths.OUTPUTS / "05_alarm_propensity_ranking.csv")
    print("\nwrote 05_alarm_propensity_ranking.csv")


if __name__ == "__main__":
    main()
