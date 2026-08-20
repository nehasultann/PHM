"""
Chronic Thermal Stress Index -- the deployable fleet health ranking.

No model. No training. A weighted tally of how much time each vehicle spends
outside safe operating limits, over a trailing window.

WHY NO MODEL
------------
Measured on forward-looking validation (alarm_propensity.py):

    persistence (past alarm burden)   Spearman 0.606   lift@20 1.51
    LightGBM, 21 features             Spearman 0.526   lift@20 1.34

The tally beats the model. Vehicles that run hot keep running hot, and a
gradient-boosted regressor adds nothing over simply counting. That is a
simplification, not a defeat: this index is auditable, needs no retraining, and
a depot engineer can verify any score by hand.

WHAT IT MEASURES
----------------
Chronic exposure, not imminent failure. High score = this pack has been
accumulating degradation stress. That is the pack-life-protection signal:
lifetime thermal dose quartiles show a 3.7x spread in event rate
(0.63 -> 2.32 events per 100 days from coolest to hottest).

It does NOT predict a failure date. See README §1.

    python alarm_index.py --window 30
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import paths
import vehicle_risk as vr

# --------------------------------------------------------------------------- #
# SCORING WEIGHTS -- every number here is justified, none is arbitrary
# --------------------------------------------------------------------------- #
#
# v2 weights, recalibrated against REAL DTC fault data (recalibrate_weights.py).
# v1 (below, kept for provenance) was set from ticket-based evidence before any
# ground truth independent of our own telemetry existed. Once dtc_summary.py
# gave us real ECU-raised faults (2,553 records, 249 vehicles), a non-negative
# least-squares fit of severity-weighted real fault burden on the four fleet
# -percentile components told a materially different story than the v1
# reasoning assumed:
#
#   component       v1    v2    evidence for v2
#   thermal         3.0   1.2   NNLS coefficient 1.23 +/- 0.17 across 5 folds.
#                               Still real, but a distant second -- v1 assumed
#                               it dominated because it was the only feature
#                               that survived TICKET-based validation.
#
#   soc_imbalance   1.0   5.0   NNLS coefficient 4.93 +/- 0.23 -- the largest
#                               component by a wide margin. v1 rated it "weak"
#                               (AUC 0.533 against tickets) because tickets are
#                               a noisy, human-filed label; against real DTC
#                               burden it is the single strongest signal here.
#
#   cooling         2.0   0.0   NNLS pins this at ~0 in 4 of 5 folds (mean 0.04).
#                               This does NOT mean cooling is unimportant -- it
#                               means cooling's correlation with real faults
#                               (rho=0.10, not independently significant) is
#                               already captured by thermal + soc_imbalance once
#                               both are in the model, i.e. it is redundant
#                               information for RANKING, not irrelevant
#                               information for DIAGNOSIS. why() below still
#                               reports it -- a vehicle flagged by thermal dose
#                               with a bad cooling gradient tells a mechanic
#                               WHERE to look even though the number didn't need
#                               it to rank the vehicle as risky.
#
#   cell_diff       0.5   0.3   Little changed. NNLS 0.29 +/- 0.22 -- still
#                               small, still nonzero, still below the 0.05V
#                               rule's own predictive value (AUC 0.450, i.e.
#                               worse than chance -- kept low, never dominant).
#
# R^2 of this fit against real weighted_faults: 0.259 on n=245. Real signal,
# modest in absolute terms -- these four components see only part of a target
# that also includes motor (MCU) and HVAC faults they have no visibility into
# (dtc_propensity.py is the model that reaches those). Re-run
# recalibrate_weights.py as the DTC history grows; this is a first
# recalibration, not a settled constant.
#
COMPONENT_WEIGHTS = {
    "thermal": 1.2,
    "cooling": 0.0,
    "soc_imbalance": 5.0,
    "cell_diff": 0.3,
}

# Rule thresholds, taken verbatim from the auto-generated ticket text:
#   "max temperature 41.0C (SEVERE, 175.2 min above threshold)"
#   "pack C diff 0.210V (threshold 0.05V, 10.6 min in high-diff state)"
T_THRESHOLD = 41.0
CELL_DELTA_THRESHOLD = 0.05
SOC_SPREAD_THRESHOLD = 10.0

DEFAULT_WINDOW = 30


def compute_index(daily: pd.DataFrame, window: int = DEFAULT_WINDOW,
                  as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per vehicle: components, composite score, rank, band, reason."""
    as_of = as_of or daily.day.max()
    lo = as_of - pd.Timedelta(days=window)
    w = daily[(daily.day > lo) & (daily.day <= as_of)].copy()

    g = w.groupby("veh")
    hours = g.hours_logged.sum().replace(0, np.nan)

    df = pd.DataFrame(index=g.size().index)
    df["days_observed"] = g.size()
    df["hours_logged"] = g.hours_logged.sum()

    # --- raw exposure, normalised to minutes per logged hour ---------------
    # Normalising matters: a vehicle driven 20 h/day accumulates more absolute
    # minutes over threshold than one driven 5 h/day without being less healthy.
    # Un-normalised uptime is INVERSELY related to risk (AUC 0.43) because
    # vehicles logging fewer hours are already off-road.
    df["min_over_41_per_hr"] = g.min_t41.sum() / hours
    df["min_cell_diff_per_hr"] = g.min_cd05.sum() / hours
    df["min_soc_imb_per_hr"] = g.min_soc10.sum() / hours
    df["min_no_cooling_per_hr"] = g.min_nocool.sum() / hours

    # --- physically weighted thermal dose ----------------------------------
    # Arrhenius: degradation rate doubles per +10 C. 10 minutes at 50 C damages
    # more than 60 minutes at 42 C, and a plain minute-count cannot express that.
    df["thermal_dose_per_hr"] = g.arr_dose.sum() / hours

    # --- cooling-circuit health --------------------------------------------
    df["cooling_gradient"] = g.tgrad_p95.mean()
    df["heat_rejection"] = g.coolant_dt_underload.mean()
    df["pack_over_coolant"] = g.pack_over_coolant_p95.mean()

    # --- ambient-adjusted: separates "hot day" from "hot pack" -------------
    if "tmax_excess" in w.columns:
        df["temp_above_ambient"] = g.tmax_excess.mean()

    # --- other health ------------------------------------------------------
    df["soc_spread"] = g.soc_spread_p95.mean()
    df["cell_delta"] = g.cell_delta_p95.mean()
    df["soh_min"] = g.soh_min.mean()
    df["insulation_min"] = g.insulation_min_p05.mean()

    # --- components, each scaled 0-100 by fleet percentile ------------------
    # Percentile rather than absolute units so components are commensurable:
    # "minutes over 41 C" and "degrees of cooling gradient" cannot be added
    # directly. Percentile also makes the score robust to seasonal drift --
    # in a hot week every vehicle's absolute exposure rises, but the RANKING
    # of vehicles against each other is what drives the worklist.
    comp = pd.DataFrame(index=df.index)
    comp["thermal"] = df.thermal_dose_per_hr.rank(pct=True) * 100
    comp["cooling"] = (df.cooling_gradient.rank(pct=True) * 100 * 0.5
                       + (1 - df.heat_rejection.rank(pct=True)) * 100 * 0.5)
    # CAVEAT (found when v2 weights made this component dominant): 93.5% of
    # vehicles read EXACTLY 0 min/h of SOC imbalance over a 30d window. Percentile
    # ranking on a distribution this zero-inflated is closer to binary ("did this
    # happen at all") than graded ("how severe") -- any nonzero reading jumps
    # straight from ~47th percentile (where all the zeros tie) into the 90s+.
    # Real signal (recalibrate_weights.py's NNLS fit is not fooled by this, it
    # sees the underlying values), but it means the exact ordering among
    # non-thermal-driven vehicles in the top ranks is coarser than it looks.
    # Worth revisiting: rank only among nonzero vehicles, or blend percentile
    # with a minimum-effect-size gate.
    comp["soc_imbalance"] = df.min_soc_imb_per_hr.rank(pct=True) * 100
    comp["cell_diff"] = df.min_cell_diff_per_hr.rank(pct=True) * 100

    total_w = sum(COMPONENT_WEIGHTS.values())
    df["stress_index"] = sum(comp[k] * v for k, v in COMPONENT_WEIGHTS.items()) / total_w
    for k in COMPONENT_WEIGHTS:
        df[f"c_{k}"] = comp[k].round(1)

    df = df.sort_values("stress_index", ascending=False)
    df["rank"] = np.arange(1, len(df) + 1)
    df["percentile"] = df.stress_index.rank(pct=True).mul(100).round(1)
    df["band"] = pd.cut(df.percentile, [-1, 50, 75, 90, 101],
                        labels=["ok", "watch", "serious", "critical"])

    def why(r):
        bits = []
        # Dose and minutes-over-41 are DIFFERENT quantities and must not be
        # conflated. Arrhenius dose integrates 2^((T-30)/10) continuously, so a
        # pack sitting at 38 C all day accumulates real damage without ever
        # crossing 41 C. Report whichever actually fired.
        if r.c_thermal >= 85:
            pct = max(1, round(100 - r.c_thermal))
            bits.append(f"thermal dose in worst {pct}% of fleet")
        if r.min_over_41_per_hr >= 1.0:
            bits.append(f"{r.min_over_41_per_hr:.1f} min/h above 41C")
        if r.c_cooling >= 85:
            bits.append(f"cooling gradient {r.cooling_gradient:.1f}C, "
                        f"heat rejection {r.heat_rejection:.2f}C (check BCS)")
        if r.get("temp_above_ambient", -99) > df.temp_above_ambient.quantile(0.85):
            bits.append(f"pack runs {r.temp_above_ambient:+.1f}C vs ambient")
        if r.c_soc_imbalance >= 90:
            bits.append(f"SOC imbalance {r.min_soc_imb_per_hr:.1f} min/h")
        if r.insulation_min < df.insulation_min.quantile(0.10):
            bits.append(f"insulation {r.insulation_min:.0f} (low)")
        return "; ".join(bits) or "elevated composite exposure"

    df["why"] = df.apply(why, axis=1)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=str(paths.OUTPUTS / "07_alarm_index.csv"))
    args = ap.parse_args()

    daily = vr.load_daily()
    idx = compute_index(daily, args.window)

    print(f"CHRONIC THERMAL STRESS INDEX")
    print(f"  as at   : {daily.day.max().date()}   trailing {args.window} days")
    print(f"  vehicles: {len(idx)}")
    print(f"  weights : {COMPONENT_WEIGHTS}\n")
    print("band distribution:")
    print(idx.band.value_counts().reindex(["critical", "serious", "watch", "ok"]).to_string())

    cols = ["rank", "stress_index", "band", "c_thermal", "c_cooling",
            "c_soc_imbalance", "c_cell_diff", "min_over_41_per_hr", "why"]
    print(f"\n=== TOP {args.top} ===")
    print(idx.head(args.top)[cols].round(2).to_string())

    idx.round(3).to_csv(args.out)
    print(f"\nwrote {args.out}  ({len(idx)} vehicles)")


if __name__ == "__main__":
    main()
