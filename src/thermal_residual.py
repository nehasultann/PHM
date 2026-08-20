"""
Conditional thermal residual: how much hotter does a pack run than its own
workload and weather justify?

THE IDEA
--------
Every model so far predicted a sparse, biased label (maintenance tickets) and
lost to a trivial baseline five times. This inverts the problem.

Instead of predicting failure, predict TEMPERATURE from conditions alone:

    expected_tmax = f(ambient, load, SOC, charging, duty cycle)

Then:

    residual = actual_tmax - expected_tmax

A positive residual means the pack is hotter than a normal pack would be doing
the same work in the same weather. That is a health signal, and it needs no
failure labels at all.

WHY THIS IS THE RIGHT PLACE FOR ML
----------------------------------
    target      temperature -- dense, 31k vehicle-days, physically measured
                (vs. ~300 sparse tickets subject to reporting collapse)
    confounds   ambient and load enter as INPUTS, so they are removed by
                construction rather than hoped away
    labels      none required

Raw thermal dose says "this vehicle is hot". Hot could mean a hot route, a hot
day, or a heavy load -- none of which is a fault. The residual says "this vehicle
is hotter THAN IT SHOULD BE", which is the thing a mechanic can act on.

CRITICAL DESIGN CONSTRAINT
--------------------------
Expected temperature must be learned from OTHER vehicles. If a vehicle's own
history trains its own expectation, a chronically overheating pack simply learns
that overheating is normal for itself, and its residual collapses to zero.

GroupKFold on vehicle enforces this: every prediction comes from a model that
never saw that vehicle. The question becomes "what would a NORMAL vehicle do
under these conditions?"

Health features are deliberately EXCLUDED from the inputs. Feeding cooling
gradient or cell delta would let the model explain away the very symptoms we are
trying to surface.

    python thermal_residual.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, roc_auc_score

import lightgbm as lgb

import paths
import vehicle_risk as vr
from phm_labels import load_interventions, is_machine_generated

# Conditions only. Nothing here describes pack HEALTH -- only what the vehicle
# was asked to do and the environment it did it in.
CONDITION_FEATURES = [
    "ambient_max", "ambient_mean",        # weather
    "ah_throughput", "cur_abs_p95",       # electrical load
    "soc_mean", "dod",                    # state of charge and cycling depth
    "min_charging", "n_charge_sessions",  # charging behaviour
    "min_resting", "hours_logged",        # duty cycle
    "min_load",                           # time under meaningful current
]

TARGETS = {
    "tmax_p95": "pack temperature",
    "coolant_dt_underload": "heat rejection",
}


def fit_residuals(daily: pd.DataFrame, target: str) -> pd.DataFrame:
    """Out-of-fold expected value and residual, grouped by vehicle."""
    feats = [c for c in CONDITION_FEATURES if c in daily.columns]
    d = daily.dropna(subset=[target]).copy()
    X = d[feats].fillna(d[feats].median())
    y = d[target].values

    oof = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=d.veh):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=42, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])

    d[f"{target}_expected"] = oof
    d[f"{target}_residual"] = y - oof
    r2 = r2_score(y, oof)
    print(f"  {target:24s} R2 = {r2:.3f}  "
          f"(residual sd {d[f'{target}_residual'].std():.2f} vs raw sd {y.std():.2f})")
    return d


def main() -> None:
    daily = vr.load_daily()
    daily["day"] = pd.to_datetime(daily["day"])
    print(f"daily rows: {len(daily):,}, vehicles {daily.veh.nunique()}\n")

    print("=== FITTING CONDITIONAL EXPECTATION (vehicle-grouped, out-of-fold) ===")
    for t in TARGETS:
        if t in daily.columns:
            daily = fit_residuals(daily, t)

    print("\nR2 is how much of temperature is explained by conditions alone.")
    print("What is left over -- the residual -- is the part conditions cannot excuse.\n")

    # ---- vehicle-level aggregation -------------------------------------------
    g = daily.groupby("veh")
    veh = pd.DataFrame({
        "days": g.size(),
        "tmax_raw": g.tmax_p95.mean(),
        "tmax_residual": g.tmax_p95_residual.mean(),
        "arr_dose_rate": g.arr_dose_rate.mean(),
        "ambient_max": g.ambient_max.mean(),
    })
    if "coolant_dt_underload_residual" in daily.columns:
        veh["cooling_residual"] = g.coolant_dt_underload_residual.mean()
    veh = veh[veh.days >= 30]

    print(f"=== VEHICLE-LEVEL RESIDUALS ({len(veh)} vehicles) ===")
    print(veh[["tmax_raw", "tmax_residual"]].describe(
        percentiles=[.05, .5, .95]).round(2).to_string())

    # ---- does the residual beat raw temperature? -----------------------------
    csv, _ = load_interventions()
    human = csv[~is_machine_generated(csv)]
    ev = human[human.vehicle_number.isin(veh.index)]
    cnt = ev.groupby("vehicle_number").size()
    veh["n_events"] = cnt.reindex(veh.index).fillna(0)

    # alarm burden over the same span, as the second, unbiased target
    alarms = daily.groupby("veh").apply(
        lambda x: (x.min_t41 >= 10).sum() / max(len(x), 1), include_groups=False)
    veh["alarm_rate"] = alarms.reindex(veh.index)

    print("\n=== DOES THE RESIDUAL BEAT RAW TEMPERATURE? ===")
    rows = []
    for label, col in [("raw mean temperature", "tmax_raw"),
                       ("Arrhenius thermal dose", "arr_dose_rate"),
                       ("CONDITIONAL RESIDUAL", "tmax_residual")]:
        if col not in veh.columns:
            continue
        r = {"predictor": label}
        for tgt in ("n_events", "alarm_rate"):
            rho, p = spearmanr(veh[col], veh[tgt])
            r[f"rho_{tgt}"] = round(rho, 3)
            r[f"p_{tgt}"] = f"{p:.1e}"
        y = (veh.n_events > 0).astype(int)
        r["AUC_any_event"] = round(roc_auc_score(y, veh[col]), 3) if y.nunique() > 1 else np.nan
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nrho_alarm_rate is partly mechanical for the raw columns (alarms ARE")
    print("temperature crossings). rho_n_events against human tickets is the")
    print("independent test.")

    # ---- the deliverable -----------------------------------------------------
    veh["residual_rank"] = veh.tmax_residual.rank(ascending=False).astype(int)
    out = veh.sort_values("tmax_residual", ascending=False)
    out.round(3).to_csv(paths.OUTPUTS / "06_thermal_residual_ranking.csv")
    print(f"\nwrote 06_thermal_residual_ranking.csv")

    print("\n=== TOP 15 — HOTTER THAN CONDITIONS JUSTIFY ===")
    show = out.head(15)[["tmax_raw", "tmax_residual", "ambient_max",
                         "n_events", "alarm_rate"]].round(2)
    print(show.to_string())

    print("\n=== FOR CONTRAST: hottest by RAW temperature ===")
    print(veh.nlargest(8, "tmax_raw")[["tmax_raw", "tmax_residual", "n_events"]]
          .round(2).to_string())
    print("\nVehicles that are hot but NOT above expectation are working hard in")
    print("hot weather, not failing. That distinction is what the residual buys.")


if __name__ == "__main__":
    main()
