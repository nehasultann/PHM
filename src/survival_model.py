"""
Genuine survival / RUL model -- the capability this project has been missing.

Every propensity/forecast model built before this used either maintenance
tickets (sparse, biased, reporting collapsed in July) or DTC codes (real, but
an ECU-code proxy for "something is wrong," not a repair event) as the target.

breakdown_events.csv (breakdown_ingest.py) is neither of those: it's the real
depot log -- an actual mechanic attended, an actual thing was done, an actual
resolution time was recorded. This is the first true event data in the
project, and it is what lets us move from "propensity" (X% likely soon) to
genuine time-to-event estimation (median N days, with a confidence band).

SURVIVAL SETUP
--------------
    origin   = start of the observation window (2026-03-01, the breakdown
               log's own start -- NOT telemetry start, so every vehicle's
               "time at risk" is measured on the same clock the events were
               recorded on)
    event    = a vehicle's FIRST logged breakdown in the window
    time     = days from origin to that first breakdown
    censored = vehicles with telemetry but no breakdown logged by the end of
               the observation window (2026-07-31) -- we know they survived
               AT LEAST that long, not that they never will
    covariates = the same telemetry features used throughout this project
               (thermal dose, cooling gradient, SOC imbalance, etc.), taken
               from the 30 days BEFORE the origin date so nothing about the
               event can leak into the features that supposedly predict it

MODELS
------
    Kaplan-Meier    fleet-wide survival curve, no covariates -- the baseline
                    "what does breakdown-free time look like for this fleet"
    Cox PH          per-vehicle risk score (hazard ratio) from telemetry
    Random Survival Forest  nonlinear alternative, compared honestly against
                    Cox PH the same way every model in this project has been
                    compared against a simpler baseline

    python survival_model.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import KFold

import paths
import vehicle_risk as vr

ORIGIN = pd.Timestamp("2026-03-01")     # breakdown log's own observation start
HORIZON = pd.Timestamp("2026-07-31")    # last day with breakdown data
FEATURE_WINDOW_DAYS = 30                # telemetry window immediately before origin
RANDOM_STATE = 42

# DTC observation window (dtc_summary.csv / dtc_forecast.py's own clock) -- NOT
# the breakdown log's clock. The two event streams start on different days
# because they come from different source systems; each survival frame uses
# the origin its own event data was actually observed on.
DTC_ORIGIN = pd.Timestamp("2026-05-30")
DTC_HORIZON = pd.Timestamp("2026-08-11")


# Telemetry can only plausibly predict failures IT CAN SEE. Mixing tyre
# punctures, accidents, and steering jams into "any breakdown" asks the model
# to forecast things that have no telemetry signature at all, and dilutes
# whatever real signal exists for the categories it CAN see. Restricted to the
# categories with a plausible electrical/thermal/BMS telemetry footprint.
TELEMETRY_RELEVANT_CATEGORIES = {"HV/Battery", "AC/Cooling", "Electrical/ITMS"}

# fixed numeric prefix per config label, matching the numbering used across
# outputs/ (latest = highest number). Only configs that actually clear the
# 15-event gate write a file; unmapped/exploratory labels fall back to no
# prefix rather than erroring, since they may never produce output at all.
OUTPUT_PREFIX = {
    "ANY breakdown (incl. tyre/accident/steering -- telemetry cannot see these)": "13",
    "TELEMETRY-RELEVANT breakdowns only (HV/Battery, AC/Cooling, Electrical/ITMS)": "14",
}


def build_survival_frame(event_categories: set[str] | None = None) -> pd.DataFrame:
    bd = pd.read_csv(paths.DATA_PROCESSED / "breakdown_events.csv", parse_dates=["date"])
    bd = bd[(bd.date >= ORIGIN) & (bd.date <= HORIZON)]
    if event_categories is not None:
        bd = bd[bd.fault_category.isin(event_categories)]

    first_event = bd.groupby("vehicle").date.min()

    daily = vr.load_daily()
    fleet = sorted(daily.veh.unique())

    # covariates from the 30 days immediately before ORIGIN -- strictly
    # pre-window, so nothing about a breakdown can leak backward into features
    X = vr.vehicle_features(
        daily, (ORIGIN - pd.Timedelta(days=FEATURE_WINDOW_DAYS)).strftime("%Y-%m-%d"),
        (ORIGIN - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    X = X.reindex(fleet)

    time_to_event = first_event.reindex(fleet)
    duration = (time_to_event.fillna(HORIZON) - ORIGIN).dt.days.clip(lower=0)
    event_observed = time_to_event.notna()

    frame = X.copy()
    frame["duration"] = duration
    frame["event"] = event_observed
    # need enough pre-window telemetry history for the features to mean anything
    frame = frame.dropna(subset=["duration"])
    frame = frame[frame.get("days_observed", pd.Series(999, index=frame.index)) >= 15]
    return frame


def build_survival_frame_dtc(severity: set[str] | None = None,
                             systems: set[str] | None = None) -> pd.DataFrame:
    """Same shape as build_survival_frame, but the event is a vehicle's FIRST
    dtc_summary.csv record matching the given filters, not a breakdown-log row.

    WHY A SECOND EVENT STREAM: the breakdown log gives 23 usable events (the
    best result in §10B) -- real, but thin. dtc_summary.csv separately has 253
    Critical-severity rows across 94 vehicles, and this project's own README
    describes Critical BMS codes (contactor adhesion, precharge failure,
    charging-current alarm) as "about as close to 'this pack is genuinely
    failing' as any signal here." Treating first Critical DTC as an event asks
    the same concordance question against ~4x the events -- a genuine second
    check on the 0.646 result, not a replacement for it (an ECU fault code is
    still not a confirmed repair the way a breakdown-log row is).

    All 253 Critical rows are system=BMS (checked directly, not assumed) --
    already the electrical/thermal-visible category the breakdown stream had
    to be restricted to by hand (TELEMETRY_RELEVANT_CATEGORIES), so no
    equivalent restriction is needed here.
    """
    dtc = pd.read_csv(paths.DATA_PROCESSED / "dtc_summary.csv")
    # NOT parse_dates=[...] on read_csv -- the +05:30 offset in every timestamp
    # makes pandas fall back to a per-row object array of Timestamps, not a
    # real datetime64 column, and .dt then fails outright ("Can only use .dt
    # accessor with datetimelike values"). format="ISO8601" because the
    # fractional-second component isn't even consistently present ("...12:18:11
    # +05:30" alongside "...09:21:58.498000+05:30") -- a single strptime format
    # string can't match both. utc=True then tz_convert(None) drops back to
    # naive so it compares against DTC_ORIGIN/DTC_HORIZON.
    dtc["first_occurrence"] = pd.to_datetime(
        dtc["first_occurrence"], format="ISO8601", utc=True).dt.tz_convert(None)
    if severity is not None:
        dtc = dtc[dtc.severity.isin(severity)]
    if systems is not None:
        dtc = dtc[dtc.system.isin(systems)]
    dtc = dtc[(dtc.first_occurrence >= DTC_ORIGIN) & (dtc.first_occurrence <= DTC_HORIZON)]

    first_event = dtc.groupby("vehicle_number").first_occurrence.min()

    daily = vr.load_daily()
    fleet = sorted(daily.veh.unique())

    X = vr.vehicle_features(
        daily, (DTC_ORIGIN - pd.Timedelta(days=FEATURE_WINDOW_DAYS)).strftime("%Y-%m-%d"),
        (DTC_ORIGIN - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    X = X.reindex(fleet)

    time_to_event = first_event.reindex(fleet)
    duration = (time_to_event.fillna(DTC_HORIZON) - DTC_ORIGIN).dt.days.clip(lower=0)
    event_observed = time_to_event.notna()

    frame = X.copy()
    frame["duration"] = duration
    frame["event"] = event_observed
    frame = frame.dropna(subset=["duration"])
    frame = frame[frame.get("days_observed", pd.Series(999, index=frame.index)) >= 15]
    return frame


def evaluate_survival_frame(frame: pd.DataFrame, label: str, origin: pd.Timestamp,
                            horizon: pd.Timestamp, prefix: str | None,
                            event_noun: str = "breakdown") -> None:
    print(f"SURVIVAL SETUP")
    print(f"  origin       : {origin.date()}")
    print(f"  horizon      : {horizon.date()}  ({(horizon-origin).days} days observed)")
    print(f"  vehicles     : {len(frame)}")
    print(f"  events (first {event_noun} observed): {int(frame.event.sum())}")
    print(f"  censored (no {event_noun} by horizon): {int((~frame.event).sum())}")
    print(f"  event rate   : {frame.event.mean()*100:.1f}%")
    print()

    # ---- 1. Kaplan-Meier: fleet-wide baseline, no covariates ----
    time_, surv_prob = kaplan_meier_estimator(frame.event.values, frame.duration.values)
    print(f"=== KAPLAN-MEIER FLEET SURVIVAL CURVE ({event_noun}-free probability) ===")
    for days in [7, 14, 30, 60, 90, 120, 150]:
        idx = np.searchsorted(time_, days, side="right") - 1
        if 0 <= idx < len(surv_prob):
            print(f"  P(no {event_noun} yet at {days:3d} days) = {surv_prob[idx]*100:5.1f}%")
    # BUG THAT WAS HERE: np.searchsorted requires an ASCENDING array; surv_prob
    # is monotonically DECREASING (starts near 1, falls toward 0), so calling
    # searchsorted directly on it returns a meaningless index -- it produced
    # "median ~4 days" against a curve that's still at 88% survival at 30 days,
    # which is a contradiction, not a result. Fixed: find the first index
    # where survival probability actually drops to or below 0.5 directly.
    below_half = np.where(surv_prob <= 0.5)[0]
    if len(below_half):
        print(f"  fleet median time-to-first-{event_noun}: ~{time_[below_half[0]]:.0f} days")
    else:
        print(f"  fleet median time-to-first-{event_noun}: not reached within "
             f"{(horizon-origin).days}-day observation window (>50% still {event_noun}-free at the end)")
    print()

    # ---- 2/3. Cox PH and Random Survival Forest, with honest CV ----
    feats = [c for c in frame.columns
             if c not in ("duration", "event") and frame[c].notna().mean() > 0.6
             and frame[c].nunique(dropna=True) > 1
             and not c.startswith(("days_observed", "hours_logged"))]
    Xm = frame[feats].fillna(frame[feats].median())

    y = np.array(list(zip(frame.event.values, frame.duration.values)),
                dtype=[("event", "?"), ("duration", "<f8")])

    print(f"features: {len(feats)} | vehicles: {len(frame)}")
    print()

    MIN_TEST_EVENTS = 2   # concordance_index_censored errors outright on a test
                          # fold with zero events ("All samples are censored"),
                          # and a fold with just one is too unstable to trust

    def cv_concordance(model_fn, name):
        scores, skipped = [], 0
        for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xm):
            if y["event"][tr].sum() < 5 or y["event"][te].sum() < MIN_TEST_EVENTS:
                skipped += 1
                continue
            m = model_fn()
            m.fit(Xm.iloc[tr], y[tr])
            pred = m.predict(Xm.iloc[te])
            c_index = concordance_index_censored(y["event"][te], y["duration"][te], pred)[0]
            scores.append(c_index)
        if len(scores) < 2:
            print(f"  {name:28s} SKIPPED -- only {len(scores)}/5 folds had >= "
                 f"{MIN_TEST_EVENTS} test events (total events: {int(y['event'].sum())}, "
                 f"too few for cross-validated comparison)")
            return None
        note = f"  [{skipped} of 5 folds skipped, too few test events]" if skipped else ""
        print(f"  {name:28s} concordance index {np.mean(scores):.3f} +/- {np.std(scores):.3f}  "
             f"({len(scores)}-fold CV, 0.5=chance, 1.0=perfect ranking){note}")
        return np.mean(scores)

    print("=== MODEL COMPARISON (concordance index -- same idea as AUC, for survival) ===")
    if int(y["event"].sum()) < 15:
        print(f"  Only {int(y['event'].sum())} events -- too few for a trustworthy cross-validated")
        print(f"  model comparison. Reporting Kaplan-Meier above and the unfitted physics")
        print(f"  baseline only; skipping Cox PH / RSF for this event definition.")
        phys_score = concordance_index_censored(
            y["event"], y["duration"], frame["arr_dose_rate_mean"].fillna(0).values)[0]
        print(f"  {'Physics (Arrhenius dose, unfitted)':28s} concordance index {phys_score:.3f}  (no CV, full data, n={int(y['event'].sum())} events)")
        print()
        return
    cph_score = cv_concordance(
        lambda: CoxPHSurvivalAnalysis(alpha=1.0), "Cox Proportional Hazards")
    rsf_score = cv_concordance(
        lambda: RandomSurvivalForest(n_estimators=200, min_samples_leaf=8,
                                     max_features="sqrt", random_state=RANDOM_STATE),
        "Random Survival Forest")

    # simple physics baseline for comparison, same discipline as every other
    # evaluation in this project: does a single unfitted feature already do the job?
    phys_score = concordance_index_censored(
        y["event"], y["duration"], frame["arr_dose_rate_mean"].fillna(0).values)[0]
    # NOTE: higher dose should mean SOONER failure (lower duration), so risk
    # score = dose directly, and concordance_index_censored expects higher
    # score = higher risk = shorter duration, which matches.
    print(f"  {'Physics (Arrhenius dose, unfitted)':28s} concordance index {phys_score:.3f}  (no CV, full data)")
    print()

    candidates = [("Cox PH", cph_score), ("RSF", rsf_score), ("Physics (unfitted)", phys_score)]
    best_name, best_score = max(candidates, key=lambda t: t[1])
    # A meaningful result needs to clear chance (0.5) by more than noise --
    # 0.53 vs 0.50 is not a finding, it is two numbers within sampling noise of
    # each other. Do not report "X wins" when nothing actually beat chance.
    if best_score < 0.60:
        print(f"VERDICT: none of these clear chance (0.5) by a meaningful margin "
             f"(best: {best_name} at {best_score:.3f}). This feature set does NOT "
             f"reliably rank which vehicles break down first under this event "
             f"definition -- report this as a negative result, not a small win.")
    else:
        print(f"VERDICT: {best_name} ({best_score:.3f}) clears chance meaningfully.")

    # ---- per-vehicle RUL-style output using the winning model, fit on all data ----
    final_model = CoxPHSurvivalAnalysis(alpha=1.0).fit(Xm, y) if cph_score >= rsf_score else \
        RandomSurvivalForest(n_estimators=200, min_samples_leaf=8, max_features="sqrt",
                             random_state=RANDOM_STATE).fit(Xm, y)

    surv_funcs = final_model.predict_survival_function(Xm)
    rows = []
    for veh, sf in zip(frame.index, surv_funcs):
        probs = sf(sf.x)
        median_days = None
        below_half = np.where(probs <= 0.5)[0]
        if len(below_half):
            median_days = sf.x[below_half[0]]
        rows.append({"veh": veh, f"median_days_to_{event_noun.replace(' ', '_')}": median_days,
                     f"p_{event_noun.replace(' ', '_')}_within_30d": 1 - np.interp(30, sf.x, probs, left=1.0, right=probs[-1]),
                     f"p_{event_noun.replace(' ', '_')}_within_90d": 1 - np.interp(90, sf.x, probs, left=1.0, right=probs[-1])})
    out = pd.DataFrame(rows).sort_values(f"p_{event_noun.replace(' ', '_')}_within_30d", ascending=False)
    slug = "".join(c if c.isalnum() else "_" for c in label.lower())[:40]
    fname = f"{prefix}_survival_rul_{slug}.csv" if prefix else f"survival_rul_{slug}.csv"
    out_path = paths.OUTPUTS / fname
    out.round(3).to_csv(out_path, index=False)
    print(f"\nwrote {out_path}  ({len(out)} vehicles)")
    print(f"\n=== TOP 10 HIGHEST NEAR-TERM {event_noun.upper()} RISK ===")
    print(out.head(10).to_string(index=False))
    print()


def run(event_categories: set[str] | None, label: str) -> None:
    print("#" * 78)
    print(f"# {label}")
    print("#" * 78)
    frame = build_survival_frame(event_categories)
    evaluate_survival_frame(frame, label, ORIGIN, HORIZON, OUTPUT_PREFIX.get(label))


def run_dtc(severity: set[str] | None, systems: set[str] | None, label: str, prefix: str) -> None:
    print("#" * 78)
    print(f"# {label}")
    print("#" * 78)
    frame = build_survival_frame_dtc(severity, systems)
    evaluate_survival_frame(frame, label, DTC_ORIGIN, DTC_HORIZON, prefix, event_noun="Critical DTC")


if __name__ == "__main__":
    # Run both so the effect of restricting to telemetry-relevant fault
    # categories is directly visible, not asserted.
    run(None, "ANY breakdown (incl. tyre/accident/steering -- telemetry cannot see these)")
    run(TELEMETRY_RELEVANT_CATEGORIES, "TELEMETRY-RELEVANT breakdowns only (HV/Battery, AC/Cooling, Electrical/ITMS)")
    run({"HV/Battery"}, "HV/BATTERY ONLY -- the tightest, most defensible event definition")

    # EXPLORATORY: per-fault-type survival, i.e. "which fault, in what window"
    # in one answer instead of two separate models. Expected to be underpowered
    # -- HV/Battery alone (9 events) already couldn't be cross-validated, and
    # these are comparably small -- but run and reported honestly either way,
    # since the alternative is guessing at the answer instead of checking it.
    run({"AC/Cooling"}, "AC/COOLING ONLY -- exploratory per-fault-type split")
    run({"Electrical/ITMS"}, "ELECTRICAL/ITMS ONLY -- exploratory per-fault-type split")

    # NEW: a second, denser event stream -- first Critical-severity DTC instead
    # of a breakdown-log row. 94 events vs. the breakdown stream's 23, a genuine
    # stress-test of the 0.646 concordance result against ~4x the sample.
    run_dtc({"Critical"}, None,
           "CRITICAL DTC first occurrence -- denser event stream vs breakdown log",
           prefix="25")
