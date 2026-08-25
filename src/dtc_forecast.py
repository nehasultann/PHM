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

NEW: MCU + within-vehicle pack-asymmetry candidate features
-------------------------------------------------------------
Every earlier version of this module only ever saw battery-pack features
(vehicle_risk.vehicle_features). Two candidate groups are folded in as of
this pass, both reusing data already ingested elsewhere in the project --
no new collection:

  * MCU/motor telemetry (mcu_features.vehicle_features) -- motor/controller
    temperature and thermal-dose features, same feature window. Does NOT
    include power/load/regen intensity: the power sensor doesn't exist before
    2026-08-04, so those columns are 100% NaN over this feature window --
    confirmed directly, not assumed (see mcu_features.py CURATED comment).
  * Within-vehicle pack asymmetry (vehicle_risk.pack_asymmetry_features) --
    which pack (not just how much) diverges from this vehicle's own 3-pack
    mean, and how consistently. Self-referencing, immune to fleet
    composition, unlike the fleet-percentile soc_spread_p95 baseline.

Both are added as CANDIDATE features only -- they compete with the existing
feature set inside LightGBM and against the unfitted baselines below; nothing
is assumed to help before it's measured.

Calibration
-----------
AUC/lift tell you the ranking is good, not what a score MEANS. Out-of-fold
isotonic regression (evaluate_target's `calibrate_oof`) turns each raw
LightGBM score into an honestly-out-of-sample calibrated probability, refit
per CV fold on the same discipline as the classifier itself -- so a vehicle's
calibrated score never saw that vehicle's own label, at either stage.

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
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression

import lightgbm as lgb

import paths
import vehicle_risk as vr
import mcu_features as mcuf

FEATURE_START, FEATURE_END = "2026-02-05", "2026-05-29"    # strictly before DTC data exists
DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
MCU_PATH = paths.DATA_PROCESSED / "mcu_daily_features.parquet"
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
    "pack_asym_magnitude": "Pack asymmetry (unfitted, within-vehicle, NEW)",
}


def calibrate_oof(oof: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Out-of-fold isotonic calibration.

    Fitting IsotonicRegression once on the full (oof, y) pair would let the
    calibrator see every vehicle's own label -- the same leak the classifier
    OOF loop above exists to avoid. Refit per fold instead, so a vehicle's
    calibrated score is produced by a calibrator that never saw its label,
    at either stage.
    """
    cal = np.full(len(y), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=random_state).split(oof):
        if y[tr].sum() < 3 or (1 - y[tr]).sum() < 3:
            cal[te] = y[tr].mean()
            continue
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof[tr], y[tr])
        cal[te] = iso.predict(oof[te])
    return cal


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

    # calibration: does the RAW score, treated as a probability, over/under-state
    # risk? Brier score (lower is better) on the raw OOF score vs. the
    # out-of-fold-calibrated one is the honest check -- report it, don't assume
    # calibration helped just because it ran.
    cal = calibrate_oof(oof, y)
    result["brier[raw]"] = round(brier_score_loss(y, oof), 4)
    result["brier[calibrated]"] = round(brier_score_loss(y, cal), 4)

    result["_oof"] = oof
    result["_calibrated"] = cal
    result["_model_feats"] = feats
    return result


def main() -> None:
    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    X = vr.vehicle_features(daily, FEATURE_START, FEATURE_END)

    pack_asym = vr.pack_asymmetry_features(daily, FEATURE_START, FEATURE_END)
    if len(pack_asym):
        X = X.join(pack_asym, how="left")
        print(f"pack asymmetry features joined: {len(pack_asym)} vehicles "
              f"(soc_dev_* not yet in the feature table for the rest -- see README)")
    else:
        print("pack asymmetry features: NOT AVAILABLE (feature table predates the "
              "soc_dev_{a,b,c}_mean columns -- rerun s3_features.py)")

    if MCU_PATH.exists():
        mcu_daily = pd.read_parquet(MCU_PATH)
        mcu_daily["day"] = pd.to_datetime(mcu_daily["day"])
        X_mcu = mcuf.vehicle_features(mcu_daily, FEATURE_START, FEATURE_END)
        X = X.join(X_mcu, how="left")
        print(f"MCU features joined: {len(X_mcu)} vehicles, "
              f"{X_mcu.notna().mean().mean()*100:.0f}% avg coverage over the feature window")
    else:
        print("MCU features: NOT AVAILABLE (mcu_daily_features.parquet missing -- run mcu_features.py)")

    dtc = pd.read_csv(DTC_PATH)
    target_vehicles = build_targets(dtc)

    feats = [c for c in X.columns
             if X[c].notna().mean() > 0.6 and X[c].nunique() > 3
             and not c.startswith(("days_observed", "hours_logged"))]

    print(f"FEATURE window: {FEATURE_START} -> {FEATURE_END} (strictly pre-DTC-data)")
    print(f"TARGET: fault family occurs at all in the full DTC window ({dtc.vehicle_number.nunique()} "
          f"vehicles observed, 2026-05-30 -> 08-11)")
    print(f"candidate vehicles with features: {len(X)}")
    print(f"candidate features: {len(feats)} total, "
          f"{sum(c.startswith('mcu_') for c in feats)} MCU, "
          f"{sum(c.startswith('pack_asym') for c in feats)} pack-asymmetry\n")

    results = []
    per_vehicle_scores = {"veh": X.index}
    for name, veh_set in target_vehicles.items():
        y = X.index.isin(veh_set).astype(int)
        r = evaluate_target(X, y, feats, name)
        results.append(r)
        if "_oof" in r:
            per_vehicle_scores[f"risk_{name}"] = pd.Series(r["_oof"], index=X.index)
            per_vehicle_scores[f"calibrated_risk_{name}"] = pd.Series(r["_calibrated"], index=X.index)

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

    print("\n=== CALIBRATION: does the raw score behave like a probability? "
          "(Brier score, lower=better, out-of-fold both ways) ===")
    for r in results:
        if "brier[raw]" not in r:
            continue
        raw, cal = r["brier[raw]"], r["brier[calibrated]"]
        verdict = "calibration helps" if cal < raw - 0.002 else \
                 "already close to calibrated" if cal <= raw + 0.002 else \
                 "calibration made it worse -- keep raw score"
        print(f"  {r['target']:24s} brier raw {raw:.4f}  calibrated {cal:.4f}  -> {verdict}")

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
