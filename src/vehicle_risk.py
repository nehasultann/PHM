"""
Vehicle-level breakdown propensity: which vehicles are most prone to failure.

WHY THIS REFRAME
----------------
Phase 1 and 2 asked "will THIS vehicle have an event in the next 14 days" over
31,539 vehicle-days. That target is dominated by noise: whether a ticket gets
filed on a given day depends on inspection scheduling, staffing and reporting
habits at least as much as on the battery. Three evaluations plateaued at
precision@10 ~0.17-0.23 and none cleanly beat the incumbent rules.

This module asks the better-posed question instead: over a whole observation
period, which vehicles accumulate the most failure propensity? That is:

  * 250 samples instead of 31,539 -- but each is an average over ~120 days, so
    variance is far lower;
  * insensitive to WHEN a ticket was filed, only THAT it was, which sidesteps
    the July reporting collapse;
  * it is what a depot actually acts on -- a ranked worklist, not a daily alarm.

It deliberately does NOT predict a failure date. There is no run-to-failure data
here (median downtime 1 hour, 13 events over 4 hours), so a date would be fiction.

DESIGN
------
Strictly forward-looking, two disjoint periods:

    FEATURE PERIOD  ->  aggregate telemetry behaviour per vehicle
    TARGET PERIOD   ->  severity-weighted event rate per vehicle

Both default to pre-July, because human ticket reporting collapsed in July
(182 -> 128 -> 75 tickets while machine-generated went 0 -> 0 -> 59) and any
target window reaching into it is scored against a different labelling process.

Severity weighting is the second reframe: "prone to breakdown" is not "prone to
a routine top-up". An equipment-failure RCA counts far more than a BCS gas refill.

    python vehicle_risk.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

import lightgbm as lgb

import paths
from phm_labels import load_interventions, is_machine_generated

FEATURES_PATH = paths.DATA_PROCESSED / "daily_features_s3.parquet"
ESC_PATH = paths.DATA_PROCESSED / "esc_daily.parquet"
AMBIENT_CACHE = paths.DATA_PROCESSED / "ambient_nagpur.csv"

NAGPUR_LAT, NAGPUR_LON = 21.1458, 79.0882

# Disjoint feature/target periods. Defaults chosen for vehicle COUNT, not for the
# best metric -- a 24-configuration sweep was run and selecting its winner would
# be selection bias. Results are stable across all four windows tested (see
# RESULT below), so the choice barely matters, which is the point.
FEATURE_START, FEATURE_END = "2026-03-01", "2026-05-31"
TARGET_START, TARGET_END = "2026-06-01", "2026-07-31"

MIN_DAYS_OBSERVED = 20      # a vehicle needs history for its aggregate to mean anything

PACKS = ("a", "b", "c")

# RESULT (bootstrap Spearman vs severity-weighted event score, 95% CI):
#
#   window                          physics (1 feat)      LightGBM (15 feat)   learned wins
#   F:Feb05-Apr30 T:May01-Jun30     0.258 [0.12,0.39]     0.223 [0.07,0.37]        34%
#   F:Feb05-May15 T:May16-Jun30     0.238 [0.10,0.37]     0.082 [-0.06,0.22]        1%
#   F:Feb05-May31 T:Jun01-Jun30     0.221 [0.09,0.34]     0.097 [-0.03,0.23]        3%
#   F:Mar01-May31 T:Jun01-Jul31     0.238 [0.12,0.36]     0.168 [0.03,0.30]        13%
#
# The single UNFITTED Arrhenius thermal-dose feature beats a 15-feature gradient
# boosting model in every window, and 'learned wins' never reaches 50%. With
# ~200 vehicles and ~70-110 events, a learned model is variance-limited; the
# physics prior is not. So the SHIPPED ranking is the physics score, and the
# learned model is retained only as a documented comparison.
RANK_BY = "physics"          # "physics" | "learned"

# Severity weights. A vehicle that threw an equipment failure is far more
# "breakdown-prone" than one that had a routine intervention.
W_EQUIPMENT_FAILURE = 5.0
W_LONG_DOWNTIME = 3.0
W_CRITICAL = 2.0
W_ROUTINE = 1.0


# --------------------------------------------------------------------------- #
# ambient temperature -- the free de-confounder
# --------------------------------------------------------------------------- #

def fetch_ambient(start: str, end: str) -> pd.DataFrame:
    """Daily ambient for Nagpur from Open-Meteo (free, no key). Cached."""
    if os.path.exists(AMBIENT_CACHE):
        d = pd.read_csv(AMBIENT_CACHE, parse_dates=["day"])
        if d.day.min() <= pd.Timestamp(start) and d.day.max() >= pd.Timestamp(end):
            return d
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={"latitude": NAGPUR_LAT, "longitude": NAGPUR_LON,
                "start_date": start, "end_date": end,
                "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean",
                "timezone": "Asia/Kolkata"},
        timeout=60)
    r.raise_for_status()
    t = r.json()["daily"]
    d = pd.DataFrame({"day": pd.to_datetime(t["time"]),
                      "ambient_max": t["temperature_2m_max"],
                      "ambient_min": t["temperature_2m_min"],
                      "ambient_mean": t["temperature_2m_mean"]})
    d.to_csv(AMBIENT_CACHE, index=False)
    return d


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #

def load_daily() -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_PATH)
    df["day"] = pd.to_datetime(df["day"])

    amb = fetch_ambient(FEATURE_START, "2026-08-05")
    df = df.merge(amb, on="day", how="left")

    # THE de-confounded thermal features. A pack at 41 C on a 44 C day is normal;
    # 41 C on a 28 C day is not. Absolute temperature cannot tell these apart,
    # which is why efficiency drift and thermal alarms were both seasonally
    # contaminated.
    df["tmax_excess"] = df["tmax_p95"] - df["ambient_max"]
    df["coolant_in_excess"] = df["coolant_in_p50"] - df["ambient_max"]
    df["pack_over_ambient"] = df["tmax_p95"] - df["ambient_mean"]

    if os.path.exists(ESC_PATH):
        esc = pd.read_parquet(ESC_PATH)
        esc["day"] = pd.to_datetime(esc["day"])
        esc.loc[esc.is_outlier, ["efficiency_consumed_kwh_per_km",
                                 "energy_consumed_kwh", "distance_km"]] = np.nan
        df = df.merge(esc[["veh", "day", "efficiency_consumed_kwh_per_km",
                           "energy_consumed_kwh", "distance_km"]],
                      on=["veh", "day"], how="left")
        # efficiency normalised by ambient -- removes the AC-load season effect
        df["efficiency_per_ambient"] = (df["efficiency_consumed_kwh_per_km"]
                                        / df["ambient_max"].replace(0, np.nan))
    return df


# Curated. 250 vehicles will not support 200 features -- Phase 2a showed that
# adding 85 features made things 4% WORSE. Everything here is either validated
# (thermal dose, tgrad) or physically motivated (cooling, insulation).
CURATED = [
    # thermal exposure -- the validated core
    "arr_dose_rate", "min_t41_rate", "tmax_p95", "tmax_p99",
    "tmax_excess", "pack_over_ambient",
    # cooling circuit
    "tgrad_p95", "tpack_spread_p95", "coolant_dt_underload",
    "pack_over_coolant_p95", "min_nocool_rate", "coolant_in_excess",
    # electrical health
    "soc_spread_p95", "cell_delta_p95", "soh_min",
    "insulation_min_p05", "min_contactor_open_rate",
    # duty cycle
    "ah_throughput", "dod", "n_charge_sessions", "cur_abs_p95",
]


def vehicle_features(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Collapse the feature period to one row per vehicle."""
    w = df[(df.day >= start) & (df.day <= end)].copy()
    cols = [c for c in CURATED if c in w.columns]

    g = w.groupby("veh")
    out = g[cols].mean().add_suffix("_mean")
    out = out.join(g[cols].quantile(0.95).add_suffix("_p95"))
    out["days_observed"] = g.size()
    out["hours_logged_total"] = g["hours_logged"].sum()

    # Trend: is the vehicle getting worse over the feature period? Slope per 30d.
    for c in ["arr_dose_rate", "tmax_excess", "tgrad_p95", "coolant_dt_underload",
              "soh_min", "cell_delta_p95"]:
        if c not in w.columns:
            continue
        slopes = {}
        for veh, gg in w.groupby("veh"):
            gg = gg.sort_values("day").dropna(subset=[c])
            if len(gg) < 10:
                continue
            x = (gg.day - gg.day.min()).dt.days.values.astype(float)
            slopes[veh] = np.polyfit(x, gg[c].values, 1)[0] * 30
        out[f"{c}_slope30"] = pd.Series(slopes)

    return out[out.days_observed >= MIN_DAYS_OBSERVED]


def pack_asymmetry_features(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Within-vehicle pack-to-pack SOC asymmetry -- self-referencing, immune to
    fleet composition, unlike the fleet-percentile `soc_spread_p95`.

    `soc_spread` (in s3_features.py) is magnitude only: max(pack) - min(pack)
    can't tell "pack C is always the low one" from "a different pack drifts
    low every day". `soc_dev_{a,b,c}_mean` (also s3_features.py) instead keeps
    each pack's signed daily deviation from THAT VEHICLE's own 3-pack mean --
    three packs on one bus share ambient and duty cycle, so this needs no
    fleet normalisation at all. Two vehicle-level features come out of it:

        pack_asym_magnitude    signed mean deviation of whichever pack sits
                                furthest from this vehicle's own mean over the
                                whole window -- continuous, not thresholded
        pack_asym_consistency  fraction of days that SAME pack is also that
                                day's most-deviant pack (~0.33 = the outlier
                                pack is essentially random day to day, i.e.
                                noise; 1.0 = one pack diverges every day, i.e.
                                a persistent, probably-real imbalance)

    Requires the s3_features.py v2 schema (soc_dev_*_mean columns). Returns an
    empty frame on an older feature table so callers can join it unconditionally.
    """
    dev_cols = [f"soc_dev_{p}_mean" for p in PACKS]
    if not all(c in df.columns for c in dev_cols):
        return pd.DataFrame()

    w = df[(df.day >= start) & (df.day <= end)]
    rows = {}
    for veh, gg in w.groupby("veh"):
        dev = gg[dev_cols].dropna(how="all")
        if len(dev) < 10:
            continue
        window_mean = dev.mean()                     # this vehicle's per-pack mean over the window
        dominant = window_mean.abs().idxmax()         # which pack sits furthest out, on average
        daily_dominant = dev.abs().idxmax(axis=1)      # which pack is furthest out EACH day
        rows[veh] = {
            "pack_asym_magnitude": window_mean[dominant],
            "pack_asym_consistency": (daily_dominant == dominant).mean(),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# target
# --------------------------------------------------------------------------- #

def vehicle_target(csv: pd.DataFrame, start: str, end: str,
                   fleet: set[str]) -> pd.DataFrame:
    """Severity-weighted event count per vehicle over the target period."""
    human = csv[~is_machine_generated(csv)].copy()
    ev = human[(human.issue_reported_date >= start) &
               (human.issue_reported_date <= end)].copy()
    ev = ev[ev.vehicle_number.isin(fleet)]
    ev["dt"] = pd.to_numeric(ev["downtime_hours"], errors="coerce")

    w = np.full(len(ev), W_ROUTINE)
    w = np.where(ev.severity.eq("critical").values, W_CRITICAL, w)
    w = np.where(ev.dt.gt(2).fillna(False).values, W_LONG_DOWNTIME, w)
    w = np.where(ev.rca_category.eq("equipment_failure").values, W_EQUIPMENT_FAILURE, w)
    ev["weight"] = w

    agg = ev.groupby("vehicle_number").agg(
        n_events=("id", "size"),
        weighted=("weight", "sum"),
        n_severe=("weight", lambda s: int((s >= W_LONG_DOWNTIME).sum())),
    )
    agg.index.name = "veh"
    return agg


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def rank_metrics(y_true: np.ndarray, score: np.ndarray, name: str) -> dict:
    order = np.argsort(-score)
    res = {"model": name}
    rho, p = spearmanr(score, y_true)
    res["spearman"] = round(rho, 3)
    res["p_value"] = f"{p:.1e}"
    base = (y_true > 0).mean()
    for k in (10, 20, 40):
        top = y_true[order[:k]]
        res[f"hit@{k}"] = round((top > 0).mean(), 3)
    res["lift@20"] = round(res["hit@20"] / base, 2) if base else np.nan
    res["capture@40"] = round(y_true[order[:40]].sum() / y_true.sum(), 3)
    return res


def main() -> None:
    if not os.path.exists(FEATURES_PATH):
        sys.exit(f"{FEATURES_PATH} not found -- run s3_features.py first")

    daily = load_daily()
    print(f"daily table   : {len(daily):,} rows, {daily.veh.nunique()} vehicles")
    print(f"ambient joined: {daily.ambient_max.notna().mean()*100:.0f}% of rows, "
          f"range {daily.ambient_max.min():.1f}-{daily.ambient_max.max():.1f} C\n")

    X = vehicle_features(daily, FEATURE_START, FEATURE_END)
    csv, _ = load_interventions()
    Y = vehicle_target(csv, TARGET_START, TARGET_END, set(X.index))

    d = X.join(Y).fillna({"n_events": 0, "weighted": 0.0, "n_severe": 0})
    print(f"FEATURE period {FEATURE_START} -> {FEATURE_END}")
    print(f"TARGET  period {TARGET_START} -> {TARGET_END}")
    print(f"vehicles       : {len(d)}")
    print(f"  with >=1 event : {(d.n_events > 0).sum()} ({(d.n_events>0).mean()*100:.0f}%)")
    print(f"  with severe    : {(d.n_severe > 0).sum()}")
    print(f"  weighted score : mean {d.weighted.mean():.2f}, max {d.weighted.max():.0f}\n")

    feats = [c for c in d.columns
             if c not in ("n_events", "weighted", "n_severe")
             and d[c].notna().mean() > 0.6 and d[c].nunique() > 3]
    Xm = d[feats].fillna(d[feats].median())
    y = d["weighted"].values

    print(f"features: {len(feats)} for {len(d)} vehicles "
          f"({len(d)/len(feats):.1f} samples per feature)\n")

    # --- baseline: unfitted physics score ---
    rows = [rank_metrics(y, d["arr_dose_rate_mean"].fillna(0).values,
                         "A. Physics: Arrhenius dose (unfitted)")]
    if "tmax_excess_mean" in d.columns:
        rows.append(rank_metrics(y, d["tmax_excess_mean"].fillna(0).values,
                                 "B. Ambient-adjusted temp excess (unfitted)"))

    # --- learned, out-of-fold so nothing is scored on its own training data ---
    oof = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=42).split(Xm):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                              min_child_samples=25, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0,
                              random_state=42, verbose=-1)
        m.fit(Xm.iloc[tr], y[tr])
        oof[te] = m.predict(Xm.iloc[te])
    rows.append(rank_metrics(y, oof, "C. LightGBM (out-of-fold)"))

    res = pd.DataFrame(rows)
    print("=== VEHICLE-LEVEL RANKING: features from period 1 -> events in period 2 ===")
    print(res.to_string(index=False))
    print(f"\nbase rate (any event in target period): {(y > 0).mean():.3f}")

    # --- final model on all data, for the deliverable ranking ---
    final = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7,
                              min_child_samples=25, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0,
                              random_state=42, verbose=-1).fit(Xm, y)
    imp = pd.Series(final.feature_importances_, index=feats).sort_values(ascending=False)
    print("\n=== TOP 15 FEATURES ===")
    for k, v in imp.head(15).items():
        print(f"  {v:>5}  {k}")

    # --- shipped ranking: physics, because it wins (see RESULT at top) ---
    out = d.copy()
    out["learned_score"] = oof
    out["physics_score"] = d["arr_dose_rate_mean"].fillna(d["arr_dose_rate_mean"].median())
    key = "physics_score" if RANK_BY == "physics" else "learned_score"
    out["risk_percentile"] = out[key].rank(pct=True).mul(100).round(1)
    out = out.sort_values(key, ascending=False)
    out["risk_rank"] = np.arange(1, len(out) + 1)

    def band(p):
        return "critical" if p >= 90 else "serious" if p >= 75 else \
               "watch" if p >= 50 else "ok"
    out["band"] = out.risk_percentile.apply(band)

    def reason(r):
        bits = []
        if r.arr_dose_rate_mean > d.arr_dose_rate_mean.quantile(0.85):
            bits.append(f"thermal dose {r.arr_dose_rate_mean:.0f}/h (top 15%)")
        if r.get("tmax_excess_mean", -99) > d.tmax_excess_mean.quantile(0.85):
            bits.append(f"pack runs {r.tmax_excess_mean:+.1f}C vs ambient")
        if r.get("tgrad_p95_mean", 0) > d.tgrad_p95_mean.quantile(0.85):
            bits.append(f"cooling gradient {r.tgrad_p95_mean:.1f}C (check BCS)")
        if r.get("coolant_dt_underload_mean", 9) < d.coolant_dt_underload_mean.quantile(0.15):
            bits.append(f"low heat rejection ({r.coolant_dt_underload_mean:.2f}C under load)")
        if r.n_events >= 3:
            bits.append(f"{int(r.n_events)} events in target period")
        return "; ".join(bits) or "elevated composite thermal exposure"

    out["why"] = out.apply(reason, axis=1)

    cols = ["risk_rank", "risk_percentile", "band", "physics_score", "learned_score",
            "n_events", "n_severe", "weighted", "arr_dose_rate_mean",
            "tmax_excess_mean", "tgrad_p95_mean", "coolant_dt_underload_mean",
            "soh_min_mean", "why"]
    out[[c for c in cols if c in out.columns]].round(3).to_csv(
        paths.OUTPUTS / "04_vehicle_risk_ranking.csv")
    print(f"\nwrote 04_vehicle_risk_ranking.csv  (ranked by {RANK_BY})")

    print("\n=== OPERATIONAL VIEW — physics ranking ===")
    yv = out["weighted"].values
    print(f"{'inspect top':>12s} {'mean weighted':>14s} {'vs fleet':>9s} {'events captured':>17s}")
    for k in (10, 20, 30, 50):
        sel = yv[:k]
        print(f"{k:>12d} {sel.mean():>14.2f} {sel.mean()/yv.mean():>8.2f}x "
              f"{sel.sum()/yv.sum()*100:>16.1f}%")
    print(f"{'fleet mean':>12s} {yv.mean():>14.2f}")

    print("\n=== TOP 15 MOST BREAKDOWN-PRONE ===")
    show = out.head(15)[["risk_rank", "risk_percentile", "band", "n_events", "why"]]
    print(show.to_string(index=True))


if __name__ == "__main__":
    main()
