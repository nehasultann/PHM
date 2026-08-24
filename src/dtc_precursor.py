"""
What does telemetry look like in the days BEFORE a DTC fires -- BMS and MCU
together, against the vehicle's own quiet-period baseline.

THIS IS NOT A FORECASTING MODULE. Read that twice before touching the design.
--------------------------------------------------------------------------
Every other *_forecast.py / *_survival.py / *_propensity.py module in this
project enforces FEATURE_END < TARGET_START: features from a period that ends
before the target period begins, so a score can be produced for a vehicle
whose outcome is genuinely still unknown. That is what makes those numbers
deployable.

This module asks a different, retrospective question: for faults that HAVE
ALREADY HAPPENED, what did the telemetry look like immediately beforehand?
There is no future being predicted here, and no leak-free boundary to
enforce -- the event is already known when its own lead-in window is read.
The output is a description of precursor SIGNATURES, not a risk score for an
unresolved vehicle. Do not wire this into a ranking or a "risk" column, and
do not present its p-values as validating a forecast -- that would smuggle a
retrospective, event-conditioned finding into the leak-free-by-construction
half of this project, which is exactly the discipline every other module here
exists to protect.

Any feature found significant here is a CANDIDATE for a future engineered
forecasting feature (e.g. "trailing 3-day slope of X"), to be tested the
correct way -- chronological, forward split, beat-the-baseline -- in a
propensity/forecast module, not shipped as-is from here.

WHY BMS AND MCU TOGETHER
-------------------------
Every model up to now saw only the battery pack. But 90.91 "Overheat machine"
(system=MCU, subsystem=Motor) is 63% of every DTC ever raised (7,722 of
12,251 rows in dtc_summary_daily.csv) -- the single largest fault category in
the fleet -- and dtc_forecast.py already found it unforecastable as a binary
target precisely because it is near-universal (98%+ positive rate: almost
every vehicle eventually raises it, so "will it occur" carries no
discriminative power). That is a statement about the LABEL's shape, not proof
the motor's condition is unknowable. This asks the question raw motor
telemetry can actually answer: what changes right before it fires, and does a
BATTERY-side signal (thermal load, SOC imbalance) show up before a MOTOR
fault, or vice versa -- a genuinely new question, since no earlier module in
this project had motor telemetry to test it with.

METHOD -- case-crossover, the vehicle as its own control
---------------------------------------------------------
A model comparing "vehicles with high thermal dose" to "vehicles with low
thermal dose" would mostly rediscover that some buses just run hot always --
exactly the confound thermal_residual.py was built to remove for temperature
specifically. This generalises that idea to every feature and every fault:

  1. Reconstruct EPISODES per (vehicle, fault family) from dtc_summary_daily's
     day-level occurrence rows: consecutive active days (allowing a single
     quiet day, EPISODE_GAP_DAYS=1, to bridge an ordinary reporting gap
     without splitting one ongoing problem into many) collapse into one
     episode, keyed by its first day.
  2. LEAD window: the LEAD_DAYS days immediately before an episode's first
     day (inclusive of the day before, exclusive of the event day itself --
     no peeking at the day the fault already fired).
  3. BASELINE: that SAME vehicle's mean over every day that is NOT within
     LEAD_DAYS + BASELINE_BUFFER_DAYS of ANY episode of that fault family --
     a genuinely quiet stretch for that specific vehicle, not a fleet
     average, which is what makes this a within-vehicle comparison rather
     than a between-vehicle one.
  4. delta = lead-window value - that vehicle's own baseline value, one delta
     per episode per feature. A chronic vehicle with 20 episodes contributes
     20 deltas, each still centred on ITS OWN normal -- exactly the additional
     statistical weight dtc_recurrence.py argued for, applied here to a
     descriptive question instead of a survival one.
  5. Wilcoxon signed-rank test on the delta distribution per (target,
     feature): is the shift away from zero real, or could a heavy-tailed but
     zero-median distribution produce it by chance. Non-parametric by the same
     reasoning spearmanr is used everywhere else in this project -- these
     features are skewed, not normal.
  6. Benjamini-Hochberg FDR within each target's feature list (reusing
     correlation_matrix.py's fdr_bh), because every target here is tested
     against ~27 features and the weak targets must not borrow significance
     budget from the strong ones.

MIN_EPISODES=15, same gate as everywhere else that fits a distribution on
observed counts in this project (dtc_survival.py, dtc_recurrence.py,
evaluate_target in dtc_forecast.py).

    python dtc_precursor.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import paths
import vehicle_risk as vr
from correlation_matrix import fdr_bh

DTC_PATH = paths.DATA_PROCESSED / "dtc_summary_daily.csv"
MCU_PATH = paths.DATA_PROCESSED / "mcu_daily_features.parquet"
OUTPUT = paths.OUTPUTS / "24_dtc_precursor_signature.csv"

LEAD_DAYS = 3                 # the lead-in window read before each episode
EPISODE_GAP_DAYS = 1          # quiet days tolerated within one ongoing episode
BASELINE_BUFFER_DAYS = 7      # extra clearance around episodes for "quiet" days
MIN_EPISODES = 15

# Fault families, same style as dtc_forecast.TARGETS -- filters over the DTC
# row-level frame. any_mcu_fault / motor_overheat are new here: no earlier
# module had motor telemetry to test them against.
TARGETS = {
    "any_critical_fault": lambda d: d.severity.eq("Critical"),
    "any_bms_fault": lambda d: d.system.eq("BMS"),
    "any_mcu_fault": lambda d: d.system.eq("MCU"),        # dominated by 90.91
    "any_hvac_fault": lambda d: d.system.eq("HVAC"),
    "charging_current_alarm": lambda d: d.dtc_code.astype(str).isin(["93.98", "83.98"]),
    "cell_balance_alarm": lambda d: d.dtc_code.astype(str).isin(["71.87", "91.87", "81.87"]),
}

BMS_FEATURES = [c for c in vr.CURATED if c not in ("dod", "n_charge_sessions")]
MCU_FEATURES = ["motor_temp_p95", "mcu_temp_p95", "motor_speed_p95",
                "power_abs_p95", "motor_arr_dose_rate", "mcu_arr_dose_rate",
                "min_motor_hot_rate", "min_mcu_hot_rate", "min_regen_rate"]


def load_mcu() -> pd.DataFrame:
    df = pd.read_parquet(MCU_PATH)
    df["day"] = pd.to_datetime(df["day"])
    return df


def build_episodes(dtc: pd.DataFrame, target_name: str, fn) -> pd.DataFrame:
    """First day of each (vehicle, fault-family) episode.

    Collapses day-level occurrence rows into episodes so a fault that fires on
    5 consecutive days counts once, not 5 times -- otherwise a single ongoing
    event would masquerade as 5 independent "cases" and inflate both the
    episode count and the apparent statistical weight of that vehicle.
    """
    active = (dtc.loc[fn(dtc), ["vehicle_number", "day"]]
                 .drop_duplicates()
                 .sort_values(["vehicle_number", "day"]))
    if active.empty:
        return pd.DataFrame(columns=["veh", "episode_start"])

    rows = []
    for veh, g in active.groupby("vehicle_number"):
        days = g["day"].sort_values().tolist()
        ep_start = days[0]
        prev = days[0]
        for d in days[1:]:
            if (d - prev).days > EPISODE_GAP_DAYS + 1:
                rows.append((veh, ep_start))
                ep_start = d
            prev = d
        rows.append((veh, ep_start))
    return pd.DataFrame(rows, columns=["veh", "episode_start"])


def vehicle_baseline_and_lead(daily: pd.DataFrame, feature: str, episodes: pd.DataFrame,
                              all_episode_days: dict[str, set]) -> pd.DataFrame:
    """Per episode: (lead-window mean, that vehicle's own baseline mean).

    `all_episode_days[veh]` is every day within LEAD_DAYS+BASELINE_BUFFER_DAYS
    of ANY episode of this fault family for that vehicle -- excluded from the
    baseline so a chronic vehicle's baseline isn't itself contaminated by
    lead-in windows from its OTHER episodes.
    """
    d = daily[["veh", "day", feature]].dropna(subset=[feature])
    out = []
    for veh, grp in episodes.groupby("veh"):
        vd = d[d.veh == veh].set_index("day")[feature]
        if vd.empty:
            continue
        excluded = all_episode_days.get(veh, set())
        baseline_days = vd.index.difference(pd.DatetimeIndex(sorted(excluded)))
        baseline_val = vd.loc[baseline_days].mean() if len(baseline_days) else np.nan
        for ep_start in grp["episode_start"]:
            lead_start = ep_start - pd.Timedelta(days=LEAD_DAYS)
            lead_end = ep_start - pd.Timedelta(days=1)
            lead_days = vd.index[(vd.index >= lead_start) & (vd.index <= lead_end)]
            lead_val = vd.loc[lead_days].mean() if len(lead_days) else np.nan
            out.append({"veh": veh, "episode_start": ep_start,
                       "lead_value": lead_val, "baseline_value": baseline_val})
    return pd.DataFrame(out)


def exclusion_zone(episode_starts: pd.Series) -> set:
    """Every calendar day within LEAD_DAYS+BASELINE_BUFFER_DAYS of an episode start."""
    zone = set()
    span = LEAD_DAYS + BASELINE_BUFFER_DAYS
    for start in episode_starts:
        for offset in range(-span, span + 1):
            zone.add(start + pd.Timedelta(days=offset))
    return zone


def test_feature(daily: pd.DataFrame, feature: str, episodes: pd.DataFrame) -> dict | None:
    all_days = {veh: exclusion_zone(g["episode_start"])
               for veh, g in episodes.groupby("veh")}
    paired = vehicle_baseline_and_lead(daily, feature, episodes, all_days)
    paired = paired.dropna(subset=["lead_value", "baseline_value"])
    if len(paired) < MIN_EPISODES:
        return None

    delta = paired.lead_value - paired.baseline_value
    if (delta == 0).all():
        return None
    try:
        stat, p = wilcoxon(delta)
    except ValueError:
        return None

    return {"feature": feature, "n_episodes": len(paired),
           "n_vehicles": paired.veh.nunique(),
           "median_delta": round(float(delta.median()), 4),
           "direction": "elevated before the fault" if delta.median() > 0
                        else "suppressed before the fault",
           "p": p}


def run_target(name: str, fn, dtc: pd.DataFrame, bms_daily: pd.DataFrame,
               mcu_daily: pd.DataFrame) -> pd.DataFrame:
    episodes = build_episodes(dtc, name, fn)
    n_episodes, n_veh = len(episodes), episodes.veh.nunique() if len(episodes) else 0
    print(f"\n{'=' * 78}\n{name}: {n_episodes} episodes across {n_veh} vehicles "
         f"(after collapsing consecutive days, gap tolerance {EPISODE_GAP_DAYS}d)")
    if n_episodes < MIN_EPISODES:
        print(f"  fewer than {MIN_EPISODES} episodes -- skipping, too few for a "
             f"stable estimate.")
        return pd.DataFrame()

    rows = []
    for feat in BMS_FEATURES:
        r = test_feature(bms_daily, feat, episodes)
        if r:
            r["source"] = "BMS"
            rows.append(r)
    for feat in MCU_FEATURES:
        r = test_feature(mcu_daily, feat, episodes)
        if r:
            r["source"] = "MCU"
            rows.append(r)

    if not rows:
        print("  no feature had enough paired episodes to test.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["p_fdr"] = fdr_bh(df["p"].values)
    df["significant"] = df["p_fdr"] < 0.05
    df["target"] = name
    df = df.sort_values("p_fdr")

    sig = df[df.significant]
    print(f"  {len(sig)}/{len(df)} features significant after FDR correction "
         f"(n={n_episodes} episodes, {n_veh} vehicles)")
    if len(sig):
        print(sig[["source", "feature", "median_delta", "direction", "p_fdr",
                   "n_episodes"]].to_string(index=False))
    return df


def main() -> None:
    if not DTC_PATH.exists():
        raise SystemExit(f"{DTC_PATH} not found -- run dtc_summary.py with "
                         f"--chunk-days 1 first (day-level occurrence dates "
                         f"are required to build episodes; the 20-day-chunk "
                         f"dtc_summary.csv smears episodes across up to 20 "
                         f"days and cannot be used here).")
    if not MCU_PATH.exists():
        raise SystemExit(f"{MCU_PATH} not found -- run mcu_features.py first.")

    dtc = pd.read_csv(DTC_PATH)
    dtc["day"] = pd.to_datetime(dtc["day"])
    bms_daily = vr.load_daily()
    mcu_daily = load_mcu()

    print(f"DTC log (daily granularity): {len(dtc):,} rows, "
         f"{dtc.day.min().date()} -> {dtc.day.max().date()}")
    print(f"BMS daily features: {len(bms_daily):,} rows | "
         f"MCU daily features: {len(mcu_daily):,} rows")
    print(f"LEAD_DAYS={LEAD_DAYS}  EPISODE_GAP_DAYS={EPISODE_GAP_DAYS}  "
         f"BASELINE_BUFFER_DAYS={BASELINE_BUFFER_DAYS}  MIN_EPISODES={MIN_EPISODES}")

    all_results = [run_target(name, fn, dtc, bms_daily, mcu_daily)
                  for name, fn in TARGETS.items()]
    combined = pd.concat([r for r in all_results if len(r)], ignore_index=True)

    if combined.empty:
        print("\nno target produced a testable result.")
        return

    cols = ["target", "source", "feature", "n_episodes", "n_vehicles",
           "median_delta", "direction", "p", "p_fdr", "significant"]
    combined[cols].round(4).to_csv(OUTPUT, index=False)
    print(f"\nwrote {OUTPUT}  ({len(combined)} (target, feature) rows)")
    print("\nTHIS IS A RETROSPECTIVE FINDING, NOT A FORECAST -- see module "
         "docstring before using any row here as a risk signal.")


if __name__ == "__main__":
    main()
