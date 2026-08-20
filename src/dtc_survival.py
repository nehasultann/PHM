"""
Time-to-event forecasting for DTC fault codes, per fault family -- answers
"which fault, in roughly what date range" instead of dtc_forecast.py's
"does it occur at all in a fixed window."

WHY DTC EVENTS INSTEAD OF THE BREAKDOWN LOG
--------------------------------------------
survival_model.py already proved genuine time-to-event modelling works on
this fleet (concordance 0.646, telemetry-relevant breakdowns) but every
attempt to split it by individual fault category fell below the 15-event CV
gate (5-14 events per category, from the 251-row depot breakdown log).
dtc_summary.py's real ECU fault codes (2,553 rows, ~250 vehicles) are a much
denser event source for the SAME fault families dtc_forecast.py already
validates as binary targets -- reusing its TARGETS definitions directly:

    any_critical_fault       94 vehicles with >=1 occurrence
    any_bms_fault            106
    any_vcu_fault              71
    charging_current_alarm     73
    cell_balance_alarm         27

All comfortably clear the 15-event gate that blocked the breakdown-based
per-fault split. This is where genuine "which fault + when" becomes possible
on today's data, not something waiting on a future data ask.

SURVIVAL SETUP -- same discipline as survival_model.py
--------------------------------------------------------
    origin   = FEATURE_END + 1 day (2026-05-30) -- the day immediately after
               dtc_forecast.py's feature window ends, so every vehicle's
               "time at risk" starts exactly where the features stop. Zero
               leakage, same boundary dtc_forecast.py already validated.
    event    = a vehicle's FIRST occurrence of the fault family, from
               dtc_summary.csv's own first_occurrence day
    time     = days from origin to that first occurrence
    censored = vehicles with telemetry but no occurrence of that fault family
               by the end of the DTC pull -- known fault-free at least that
               long, not necessarily forever
    covariates = the same curated telemetry features dtc_forecast.py uses,
               from the same pre-origin window (2026-02-05 -> 05-29)

CAVEAT -- read before trusting a predicted date range
--------------------------------------------------------
The DTC pull itself only spans ~2.5 months (2026-05-31 -> 08-11). Event
COUNTS per fault family are large enough to fit a model, but event TIMING is
compressed into a narrow band -- there hasn't been enough calendar time yet
for the model to see occurrences spread across a wide range of delays.
Predicted date ranges should be read as directional, not precise, until
dtc_summary.py has been re-pulled over more months and this is re-run
against a wider event-timing spread. Same underlying caveat survival_model.py
already carries for the breakdown-based model, for the same reason.

MODELS -- three, compared honestly like every other model in this project
----------------------------------------------------------------------------
    Cox PH (ridge)          the survival_model.py incumbent
    Coxnet (elastic-net)    regularised alternative -- already ships in
                             scikit-survival, no new dependency
    Random Survival Forest  nonlinear alternative

TRAIN / TEST SPLIT
--------------------
Every other evaluation in this project (dtc_forecast.py, survival_model.py,
this file's earlier version) used k-fold CV only -- the CV mean is itself
used to pick the winning model, so it carries a small optimism bias. This
version adds a genuine held-out test split on top: vehicles are split once
(stratified on the event indicator, so a rare fault family doesn't land all
its events in one side by chance), model SELECTION happens via 5-fold CV
on the training split only, and the winner is then scored exactly ONCE on
the untouched test split -- a number that played no part in choosing which
model won. The deployed model used for the actual date predictions is
refit on all data (train+test) afterward, same as this project's existing
practice of fitting the final shipped model on everything once CV has
already answered "does this generalise" -- the held-out number is what
tells you whether to trust that refit, not a reason to withhold data from it.

    python dtc_survival.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import KFold, train_test_split

import paths
import vehicle_risk as vr
from dtc_forecast import TARGETS, FEATURE_START, FEATURE_END, DTC_PATH

ORIGIN = pd.Timestamp(FEATURE_END) + pd.Timedelta(days=1)   # 2026-05-30
RANDOM_STATE = 42
MIN_EVENTS_FOR_CV = 15       # below this, don't attempt a cross-validated model comparison
MIN_TEST_EVENTS = 2          # a CV fold with < 2 test events is too unstable to score
TEST_SIZE = 0.2              # held-out fraction, split once, never used for model selection
MIN_TEST_EVENTS_HOLDOUT = 5  # below this, the held-out number itself is too noisy to lean on

# Strongest single real-fault predictor per recalibrate_weights.py / dtc_forecast.py's
# own baseline table -- used here as the unfitted comparison point, same discipline
# as arr_dose_rate_mean in survival_model.py.
PHYSICS_BASELINE_COL = "soc_spread_p95_mean"

OUTPUT_PATH = paths.OUTPUTS / "19_dtc_survival_by_fault_type.csv"


def build_survival_frame(dtc: pd.DataFrame, daily: pd.DataFrame, fn, horizon: pd.Timestamp) -> pd.DataFrame:
    sub = dtc[fn(dtc)]
    first_event = pd.to_datetime(sub.groupby("vehicle_number")["day"].min())

    fleet = sorted(daily.veh.unique())
    X = vr.vehicle_features(daily, FEATURE_START, FEATURE_END)
    X = X.reindex(fleet)

    time_to_event = first_event.reindex(fleet)
    duration = (time_to_event.fillna(horizon) - ORIGIN).dt.days.clip(lower=0)
    event_observed = time_to_event.notna()

    frame = X.copy()
    frame["duration"] = duration
    frame["event"] = event_observed
    frame = frame.dropna(subset=["duration"])
    # need enough pre-origin telemetry history for the features to mean anything
    frame = frame[frame.get("days_observed", pd.Series(999, index=frame.index)) >= vr.MIN_DAYS_OBSERVED]
    return frame


def cv_concordance(model_fn, name: str, Xm: pd.DataFrame, y: np.ndarray) -> float | None:
    scores, skipped = [], 0
    for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xm):
        if y["event"][tr].sum() < 5 or y["event"][te].sum() < MIN_TEST_EVENTS:
            skipped += 1
            continue
        try:
            m = model_fn()
            m.fit(Xm.iloc[tr], y[tr])
            pred = m.predict(Xm.iloc[te])
            c_index = concordance_index_censored(y["event"][te], y["duration"][te], pred)[0]
        except ArithmeticError:
            # Coxnet occasionally diverges on a fold with an unlucky small
            # event count at this alpha -- treat as an unusable fold, not a
            # crash, same as the too-few-events skip above.
            skipped += 1
            continue
        scores.append(c_index)
    if len(scores) < 2:
        print(f"  {name:28s} SKIPPED -- only {len(scores)}/5 folds had >= "
             f"{MIN_TEST_EVENTS} test events (total events: {int(y['event'].sum())})")
        return None
    note = f"  [{skipped} of 5 folds skipped, too few test events]" if skipped else ""
    print(f"  {name:28s} concordance index {np.mean(scores):.3f} +/- {np.std(scores):.3f}  "
         f"({len(scores)}-fold CV, 0.5=chance, 1.0=perfect ranking){note}")
    return float(np.mean(scores))


def survival_curve_to_dates(sf, as_of: pd.Timestamp) -> dict:
    """Convert one predicted survival function into calendar-date outputs,
    anchored at `as_of` (day 0 = as_of)."""
    probs = sf(sf.x)

    def day_at(threshold):
        idx = np.where(probs <= threshold)[0]
        return float(sf.x[idx[0]]) if len(idx) else None

    median_day = day_at(0.5)
    window_start_day = day_at(0.75)   # 25% cumulative probability -- earliest plausible
    window_end_day = day_at(0.25)     # 75% cumulative probability -- latest plausible

    def to_date(d):
        return (as_of + pd.Timedelta(days=d)).date().isoformat() if d is not None else None

    return {
        "p_within_30d": round(1 - np.interp(30, sf.x, probs, left=1.0, right=probs[-1]), 3),
        "p_within_90d": round(1 - np.interp(90, sf.x, probs, left=1.0, right=probs[-1]), 3),
        "median_predicted_date": to_date(median_day),
        "expected_window_start": to_date(window_start_day),
        "expected_window_end": to_date(window_end_day),
    }


def run(dtc: pd.DataFrame, daily: pd.DataFrame, name: str, fn, horizon: pd.Timestamp,
       as_of: pd.Timestamp, current_start: str, current_end: str) -> pd.DataFrame | None:
    print("#" * 78)
    print(f"# {name}")
    print("#" * 78)
    frame = build_survival_frame(dtc, daily, fn, horizon)
    print(f"origin       : {ORIGIN.date()}")
    print(f"horizon      : {horizon.date()}  ({(horizon-ORIGIN).days} days observed)")
    print(f"vehicles     : {len(frame)}")
    print(f"events (first occurrence observed): {int(frame.event.sum())}")
    print(f"censored (no occurrence by horizon): {int((~frame.event).sum())}")
    print(f"event rate   : {frame.event.mean()*100:.1f}%")
    print()

    time_, surv_prob = kaplan_meier_estimator(frame.event.values, frame.duration.values)
    print("=== KAPLAN-MEIER FLEET SURVIVAL CURVE (fault-free probability) ===")
    for days in [7, 14, 30, 60, 90]:
        idx = np.searchsorted(time_, days, side="right") - 1
        if 0 <= idx < len(surv_prob):
            print(f"  P(no {name} yet at {days:3d} days) = {surv_prob[idx]*100:5.1f}%")
    print()

    if int(frame.event.sum()) < MIN_EVENTS_FOR_CV:
        print(f"  Only {int(frame.event.sum())} events -- too few for a trustworthy "
             f"cross-validated model comparison. Skipping.\n")
        return None

    feats = [c for c in frame.columns
             if c not in ("duration", "event") and frame[c].notna().mean() > 0.6
             and frame[c].nunique(dropna=True) > 1
             and not c.startswith(("days_observed", "hours_logged"))]
    phys_col = PHYSICS_BASELINE_COL if PHYSICS_BASELINE_COL in frame.columns else feats[0]

    def to_y(fr: pd.DataFrame) -> np.ndarray:
        return np.array(list(zip(fr.event.values, fr.duration.values)),
                        dtype=[("event", "?"), ("duration", "<f8")])

    # ---- train/test split, stratified on the event indicator so a rarer
    # fault family doesn't land a lopsided share of its events on one side
    # by chance -- done once, up front, before anything touches the data ----
    # split on integer position, not the (pyarrow-backed string) index itself --
    # sklearn's array indexing utilities choke on that dtype directly
    train_pos, test_pos = train_test_split(
        np.arange(len(frame)), test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=frame["event"].values)
    train_frame, test_frame = frame.iloc[train_pos], frame.iloc[test_pos]
    y_train, y_test, y_full = to_y(train_frame), to_y(test_frame), to_y(frame)
    print(f"train/test split : {len(train_frame)} train ({int(train_frame.event.sum())} events)  /  "
         f"{len(test_frame)} test ({int(test_frame.event.sum())} events), stratified, held out")
    print()

    # Every model is paired with the feature set it actually uses, so the
    # low-variance single-feature Cox model is a first-class candidate, not
    # an afterthought -- this project's own recurring finding is that a small
    # number of well-chosen features beats a large multivariate model at this
    # sample size (README S6.1), so it needs to be in the comparison, not
    # assumed away.
    model_configs = {
        "Cox PH (44-feat)": (lambda: CoxPHSurvivalAnalysis(alpha=1.0), feats),
        "Coxnet (elastic-net)": (lambda: CoxnetSurvivalAnalysis(
            l1_ratio=0.9, alphas=[0.5], fit_baseline_model=True), feats),
        "Random Survival Forest": (lambda: RandomSurvivalForest(
            n_estimators=200, min_samples_leaf=8, max_features="sqrt",
            random_state=RANDOM_STATE), feats),
        "Physics-Cox (1-feat)": (lambda: CoxPHSurvivalAnalysis(alpha=0.5), [phys_col]),
    }

    print(f"features: {len(feats)} | training vehicles: {len(train_frame)}\n")
    print("=== MODEL SELECTION -- 5-fold CV on the TRAINING split only ===")
    fitted_scores = {}
    for cname, (build_fn, flist) in model_configs.items():
        Xsub = train_frame[flist].fillna(train_frame[flist].median())
        fitted_scores[cname] = cv_concordance(build_fn, cname, Xsub, y_train)

    phys_score = concordance_index_censored(
        y_train["event"], y_train["duration"], train_frame[phys_col].fillna(0).values)[0]
    print(f"  {'Physics (' + phys_col + ', unfitted)':28s} concordance index {phys_score:.3f}  (no CV, training split only)")
    print()

    candidates = [(n, s) for n, s in fitted_scores.items() if s is not None]
    candidates.append(("Physics (unfitted)", phys_score))
    best_name, best_score = max(candidates, key=lambda t: t[1])
    if best_score < 0.60:
        print(f"VERDICT: none of these clear chance (0.5) by a meaningful margin "
             f"(best: {best_name} at {best_score:.3f}). Not reliably time-forecastable "
             f"from this feature set -- reporting as a negative result.\n")
        return None
    print(f"SELECTED: {best_name} ({best_score:.3f} CV on training split)\n")

    if best_name not in model_configs:
        print(f"  best model was the unfitted physics baseline -- there is no fitted "
             f"hazard model to derive a calendar date range from, so this fault family "
             f"is skipped for the date-range output (its ranking alone is still valid, "
             f"just not a predicted date). See dtc_forecast.py's binary forecast for a "
             f"pure ranking on this target instead.\n")
        return None
    build_fn, flist = model_configs[best_name]

    # ---- HELD-OUT TEST: fit on training split only, score ONCE on the test
    # split that took no part in choosing this model -- the single most
    # honest number in this whole comparison ----
    Xm_tr = train_frame[flist].fillna(train_frame[flist].median())
    holdout_model = build_fn().fit(Xm_tr, y_train)
    Xm_te = test_frame[flist].fillna(Xm_tr.median())
    test_pred = holdout_model.predict(Xm_te)
    test_concordance = concordance_index_censored(y_test["event"], y_test["duration"], test_pred)[0]
    n_test_events = int(test_frame.event.sum())
    if n_test_events < MIN_TEST_EVENTS_HOLDOUT:
        print(f"HELD-OUT TEST concordance: {test_concordance:.3f}  ({n_test_events} test events -- "
             f"too few to trust on its own; the training-split CV number above is the more "
             f"stable estimate, this is a sanity check, not the final word)\n")
    else:
        print(f"HELD-OUT TEST concordance: {test_concordance:.3f}  ({n_test_events} events, never "
             f"touched during model selection)\n")

    # ---- deployed model: refit the winner on ALL data (train+test) so the
    # date predictions use every real event available -- the held-out number
    # above is what tells you whether to trust this, not a reason to hold
    # 20% of a small dataset back from the model that actually ships ----
    Xm_train = frame[flist].fillna(frame[flist].median())
    final_model = build_fn().fit(Xm_train, y_full)

    # ---- score CURRENT telemetry, so predictions are anchored at "now", not
    #      at the historical ORIGIN used for training/validation ----
    X_cur = vr.vehicle_features(daily, current_start, current_end)
    X_cur = X_cur.reindex(frame.index)
    Xm_cur = X_cur[flist].fillna(Xm_train.median())
    have_current = X_cur["days_observed"].notna() if "days_observed" in X_cur.columns else pd.Series(True, index=X_cur.index)

    # Cox-family models extrapolate the hazard multiplicatively -- a vehicle
    # whose current covariate sits beyond anything the model was trained on
    # can produce an unrealistically confident "any day now" prediction. Flag
    # rather than silently trust it: this is exactly what happened during
    # dry-run testing (soc_spread_p95_mean at the training set's 99th+
    # percentile drove several vehicles to a near-100%-within-a-week call).
    train_min, train_max = Xm_train.min(), Xm_train.max()
    out_of_range = ((Xm_cur < train_min) | (Xm_cur > train_max)).any(axis=1)

    surv_funcs = final_model.predict_survival_function(Xm_cur)
    rows = []
    for veh, sf, ok, oor in zip(Xm_cur.index, surv_funcs, have_current, out_of_range):
        if not ok:
            continue
        row = {"veh": veh, "beyond_training_range": bool(oor)}
        row.update(survival_curve_to_dates(sf, as_of))
        rows.append(row)
    out = pd.DataFrame(rows).set_index("veh")
    out.columns = [f"{name}__{c}" for c in out.columns]
    out = out.sort_values(f"{name}__p_within_30d", ascending=False)
    print(f"=== TOP 10 NEAREST-TERM {name.upper()} RISK (as of {as_of.date()}) ===")
    print(out.head(10).to_string())
    n_oor = int(out_of_range.reindex(out.index).sum())
    if n_oor:
        print(f"  ({n_oor}/{len(out)} vehicles have a current covariate beyond the "
             f"training range -- their date estimate is an extrapolation, treat as "
             f"less reliable than the ranking itself)")
    print()
    return out


def main() -> None:
    dtc = pd.read_csv(DTC_PATH)
    dtc["day"] = pd.to_datetime(dtc["day"])
    horizon = dtc["day"].max()

    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    as_of = daily["day"].max()
    span = pd.Timestamp(FEATURE_END) - pd.Timestamp(FEATURE_START)
    current_start = (as_of - span).strftime("%Y-%m-%d")
    current_end = as_of.strftime("%Y-%m-%d")

    print(f"TRAINING window : {FEATURE_START} -> {FEATURE_END}  (origin {ORIGIN.date()}, "
         f"horizon {horizon.date()})")
    print(f"SCORING window  : {current_start} -> {current_end}  (as-of {as_of.date()})\n")

    # Local import -- dtc_survival_timevarying.py imports FROM this module
    # (ORIGIN, build_survival_frame, ...), so importing it back at module
    # level here would be circular. Deferred to inside main() instead, by
    # which point this module is already fully initialised.
    import dtc_survival_timevarying as tv
    roll = None   # built lazily, only if a target actually needs it

    results = []
    for target_name, fn in TARGETS.items():
        if target_name in tv.TIME_VARYING_TARGETS:
            # Confirmed by a 5-seed held-out robustness sweep (see
            # dtc_survival_timevarying.py's own run()) to consistently beat
            # the fixed-covariate Cox model for exactly these two targets --
            # not a blanket swap, the other three still use the model below.
            if roll is None:
                roll = tv.build_rolling_feature(daily, "soc_spread_p95", tv.ROLL_WINDOW_DAYS)
            out = tv.deploy(target_name, fn, dtc, daily, roll, horizon, as_of)
        else:
            out = run(dtc, daily, target_name, fn, horizon, as_of, current_start, current_end)
        if out is not None:
            results.append(out)

    if not results:
        print("No fault family cleared the model-comparison bar -- nothing written.")
        return

    combined = pd.concat(results, axis=1)
    combined.to_csv(OUTPUT_PATH)
    print(f"wrote {OUTPUT_PATH}  ({len(combined)} vehicles x {len(combined.columns)} columns, "
         f"{len(results)} fault families)")


if __name__ == "__main__":
    main()
