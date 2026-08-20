"""
Forward forecast of SPECIFIC upcoming fault types, not just an aggregate score.

dtc_propensity.py already established that Feb-May telemetry predicts Jun-Aug
real DTC burden overall (LightGBM rho=0.28 vs physics 0.10). This asks the
finer question: which INDIVIDUAL fault families are actually forecastable, and
which aren't -- because "upcoming DTCs" is not one target, it's several, with
very different base rates and very different predictability.

SAME LEAK-FREE DESIGN AS dtc_propensity.py
-------------------------------------------
Features: telemetry 2026-02-05 -> 05-29, strictly before any DTC data exists.
Targets: whether each fault family occurs AT ALL in the full DTC observation
window, 2026-05-30 -> 08-11. Features and targets never overlap in time.

WHY SOME TARGETS ARE EXCLUDED
------------------------------
MCU (motor overheat) and HVAC touch 244/249 and 246/249 vehicles respectively
-- 98% and 99% positive rate. A binary classifier on a target that's almost
always "yes" has nothing to separate; it isn't a forecasting problem here, it's
a near-fleet-wide condition (see README on DTC 90.91). Left out of the binary
targets; dtc_propensity.py's continuous weighted-burden regression already
covers this via its slope/trend features.

    python dtc_forecast.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

import lightgbm as lgb

import paths
import vehicle_risk as vr

FEATURE_START, FEATURE_END = "2026-02-05", "2026-05-29"    # strictly before DTC data exists
DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
RANDOM_STATE = 42

# (label, filter function on the raw dtc frame) -- only targets with a real
# positive/negative split (roughly 20-80% positive rate) are worth a binary
# classifier. See module docstring for why MCU/HVAC are excluded.
TARGETS = {
    "any_critical_fault": lambda d: d.severity.eq("Critical"),
    "any_bms_fault": lambda d: d.system.eq("BMS"),
    "any_vcu_fault": lambda d: d.system.eq("VCU"),
    "charging_current_alarm": lambda d: d.dtc_code.astype(str).isin(["93.98", "83.98"]),
    "cell_balance_alarm": lambda d: d.dtc_code.astype(str).isin(["71.87", "91.87", "81.87"]),
}

BASELINES = {
    "arr_dose_rate_mean": "Physics (Arrhenius thermal dose)",
    "soc_spread_p95_mean": "SOC imbalance (unfitted) -- strongest single real-fault predictor per recalibration",
    "tmax_excess_mean": "Ambient-adjusted temp excess",
}


def build_targets(dtc: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, fn in TARGETS.items():
        veh = set(dtc.loc[fn(dtc), "vehicle_number"])
        rows[name] = veh
    return rows


def evaluate_target(X: pd.DataFrame, y: np.ndarray, feats: list[str], name: str) -> dict:
    pos_rate = y.mean()
    if y.sum() < 15 or (1 - y.mean()) * len(y) < 15:
        return {"target": name, "n": len(y), "pos_rate": round(pos_rate, 3),
                "note": "too few positives/negatives for a stable estimate -- skipped"}

    Xm = X[feats].fillna(X[feats].median())
    result = {"target": name, "n": len(y), "pos_rate": round(pos_rate, 3)}

    for col, label in BASELINES.items():
        if col not in X.columns:
            continue
        s = X[col].fillna(X[col].median())
        auc = roc_auc_score(y, s)
        result[f"AUC[{label.split(' ')[0]}]"] = round(auc, 3)

    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xm):
        if y[tr].sum() < 3 or (1 - y[tr]).sum() < 3:
            oof[te] = y[tr].mean()
            continue
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=7,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.6, reg_lambda=5.0,
                               random_state=RANDOM_STATE, verbose=-1)
        m.fit(Xm.iloc[tr], y[tr])
        oof[te] = m.predict_proba(Xm.iloc[te])[:, 1]

    result["AUC[LightGBM]"] = round(roc_auc_score(y, oof), 3)
    result["PR-AUC[LightGBM]"] = round(average_precision_score(y, oof), 3)

    order = np.argsort(-oof)
    k = min(20, len(y))
    result[f"precision@{k}[LightGBM]"] = round(y[order[:k]].mean(), 3)
    result[f"lift@{k}[LightGBM]"] = round(y[order[:k]].mean() / max(pos_rate, 1e-9), 2)

    result["_oof"] = oof
    result["_model_feats"] = feats
    return result


def main() -> None:
    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    X = vr.vehicle_features(daily, FEATURE_START, FEATURE_END)

    dtc = pd.read_csv(DTC_PATH)
    target_vehicles = build_targets(dtc)

    feats = [c for c in X.columns
             if X[c].notna().mean() > 0.6 and X[c].nunique() > 3
             and not c.startswith(("days_observed", "hours_logged"))]

    print(f"FEATURE window: {FEATURE_START} -> {FEATURE_END} (strictly pre-DTC-data)")
    print(f"TARGET: fault family occurs at all in the full DTC window ({dtc.vehicle_number.nunique()} "
          f"vehicles observed, 2026-05-30 -> 08-11)")
    print(f"candidate vehicles with features: {len(X)}\n")

    results = []
    per_vehicle_scores = {"veh": X.index}
    for name, veh_set in target_vehicles.items():
        y = X.index.isin(veh_set).astype(int)
        r = evaluate_target(X, y, feats, name)
        results.append(r)
        if "_oof" in r:
            per_vehicle_scores[f"risk_{name}"] = pd.Series(r["_oof"], index=X.index)

    res_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    print("=== FORWARD FORECAST, PER FAULT FAMILY ===")
    print(res_df.to_string(index=False))

    print("\n=== WHICH TARGETS ARE ACTUALLY FORECASTABLE ===")
    for r in results:
        if "AUC[LightGBM]" not in r:
            print(f"  {r['target']:24s} SKIPPED -- {r.get('note', '')}")
            continue
        best_baseline = max((v for k, v in r.items() if k.startswith("AUC[") and k != "AUC[LightGBM]"),
                            default=0.5)
        ml = r["AUC[LightGBM]"]
        verdict = "forecastable, ML adds value" if ml > best_baseline + 0.03 else \
                 "forecastable, but ML doesn't beat the simple baseline" if ml > 0.58 else \
                 "not reliably forecastable from this feature set"
        print(f"  {r['target']:24s} best-baseline AUC {best_baseline:.3f}  "
              f"LightGBM AUC {ml:.3f}  ->  {verdict}")

    out_rows = pd.DataFrame(per_vehicle_scores).set_index("veh")
    out_path = paths.OUTPUTS / "11_dtc_forecast_by_fault_type.csv"
    out_rows.round(4).to_csv(out_path)
    print(f"\nwrote {out_path}  ({len(out_rows)} vehicles x {len(out_rows.columns)} risk scores)")

    # feature importance for the target that forecasts best, for interpretability
    scored = [r for r in results if "AUC[LightGBM]" in r]
    if scored:
        best = max(scored, key=lambda r: r["AUC[LightGBM]"])
        Xm = X[best["_model_feats"]].fillna(X[best["_model_feats"]].median())
        y = X.index.isin(target_vehicles[best["target"]]).astype(int)
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=7,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.6, reg_lambda=5.0,
                               random_state=RANDOM_STATE, verbose=-1).fit(Xm, y)
        imp = pd.Series(m.feature_importances_, index=best["_model_feats"]).sort_values(ascending=False)
        print(f"\n=== TOP 10 FEATURES for best-forecasting target: {best['target']} "
              f"(AUC {best['AUC[LightGBM]']}) ===")
        for k, v in imp.head(10).items():
            print(f"  {v:>5}  {k}")


if __name__ == "__main__":
    main()
