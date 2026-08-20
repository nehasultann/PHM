"""
Recurrence model -- "how long until the NEXT occurrence" for vehicles that
already have a fault history, complementing dtc_survival.py's first-
occurrence model rather than replacing it.

THE GAP THIS FILLS
--------------------
dtc_survival.py's target is "time to FIRST occurrence of fault family X."
For a vehicle that already had that fault months ago -- and several are
chronic, MH40DC0145 fired a Critical BMS charging alarm 10 times across the
observed window -- "first occurrence" has already happened. Scoring that
vehicle forward with the first-occurrence model anyway produces exactly the
artifact found while building the day's ticket list: a handful of chronic
vehicles get near-100%-within-days "predictions" that are really just the
model extrapolating a fresh-failure hazard onto a vehicle that isn't a
fresh-failure case at all.

This file asks the right question for that population instead: given a
vehicle's most recent occurrence, and its CURRENT telemetry, how long until
the next one. Vehicles with no occurrence yet aren't covered here -- they
stay covered by dtc_survival.py's first-occurrence model. Together the two
give every vehicle a genuine answer instead of misapplying one model to both.

METHOD -- gap-time (renewal process) survival model
---------------------------------------------------------
Standard recurrent-event technique: every consecutive pair of occurrences
for a vehicle becomes one "gap" (duration = days between them, event=True),
and the time from the LAST occurrence to the end of the observed DTC window
becomes one final CENSORED gap (event=False, "still waiting for the next
one as of the data cutoff"). A vehicle with 10 occurrences contributes 9
completed gaps + 1 open one -- this is what actually gives chronic vehicles
more statistical weight, correctly, instead of the first-occurrence model's
blind spot. Covariate is the same low-variance choice that wins everywhere
else in this project (trailing 30-day SOC-imbalance mean, reusing
dtc_survival_timevarying.py's rolling-feature machinery), evaluated at each
gap's START so nothing leaks across the gap boundary.

Deployment uses CONDITIONAL survival, not raw survival: a vehicle that's
already gone 60 days without a recurrence isn't facing the same odds as one
on day 0 of its gap -- P(next occurrence within 30 MORE days | already gone
`elapsed` days without one) = 1 - S(elapsed+30)/S(elapsed). This is the
statistically correct way to read a still-open, already-aged gap; ignoring
it would either overstate risk for vehicles who've already outlasted the
risky early period, or understate it for ones running well past their usual
gap length.

VALIDATION -- same discipline as everywhere else in this project
------------------------------------------------------------------
Vehicles (not gaps) split into train/test, so a chronic vehicle's 9 gaps
never span both sides. Held-out concordance vs. an unfitted baseline
(the raw covariate itself), same low-parameter-first check every other
model here has to clear.

    python dtc_recurrence.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

import paths
from dtc_forecast import TARGETS, DTC_PATH
import vehicle_risk as vr
from dtc_survival_timevarying import build_rolling_feature, lookup_asof, ROLL_WINDOW_DAYS

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_GAPS_FOR_CV = 15
MIN_TEST_EVENTS = 2
MIN_CONCORDANCE = 0.55
PREDICTION_HORIZON_DAYS = 180

OUTPUT_PATH = paths.OUTPUTS / "23_dtc_recurrence_by_fault_type.csv"


def build_gap_frame(dtc: pd.DataFrame, fn, roll: pd.DataFrame, horizon: pd.Timestamp) -> pd.DataFrame:
    sub = dtc[fn(dtc)]
    occ_by_veh = sub.groupby("vehicle_number").day.apply(lambda s: sorted(pd.to_datetime(s.unique())))

    rows = []
    for veh, days in occ_by_veh.items():
        for i in range(len(days) - 1):
            start, end = days[i], days[i + 1]
            dur = (end - start).days
            if dur <= 0:
                continue
            val = lookup_asof(roll, veh, start)
            if val is None:
                continue
            rows.append({"veh": veh, "gap_start": start, "duration": dur, "event": True, "roll_feat": val})
        last = days[-1]
        dur = (horizon - last).days
        if dur > 0:
            val = lookup_asof(roll, veh, last)
            if val is not None:
                rows.append({"veh": veh, "gap_start": last, "duration": dur, "event": False, "roll_feat": val})
    return pd.DataFrame(rows)


def deploy(target_name: str, fn, dtc: pd.DataFrame, roll: pd.DataFrame,
          final_model: CoxPHSurvivalAnalysis, as_of: pd.Timestamp,
          train_min: float, train_max: float) -> pd.DataFrame:
    sub = dtc[fn(dtc)]
    last_occ = sub.groupby("vehicle_number").day.max()
    grid = np.arange(0, PREDICTION_HORIZON_DAYS + 1, dtype=float)   # days from NOW, not from gap start

    rows = []
    for veh, last in last_occ.items():
        last = pd.Timestamp(last)
        cur_val = lookup_asof(roll, veh, as_of)
        if cur_val is None:
            continue
        elapsed = max((as_of - last).days, 0)
        sf = final_model.predict_survival_function(np.array([[cur_val]]))[0]
        probs = sf(sf.x)
        s_elapsed = float(np.interp(elapsed, sf.x, probs, left=1.0, right=probs[-1]))
        if s_elapsed <= 1e-9:
            continue   # already "certain" to have recurred by now under the fitted curve -- no forward info to give
        cond = np.interp(elapsed + grid, sf.x, probs, left=1.0, right=probs[-1]) / s_elapsed

        def day_at(threshold: float) -> float | None:
            idx = np.where(cond <= threshold)[0]
            return float(grid[idx[0]]) if len(idx) else None

        def to_date(d: float | None) -> str | None:
            return (as_of + pd.Timedelta(days=d)).date().isoformat() if d is not None else None

        rows.append({
            "veh": veh,
            "beyond_training_range": bool(cur_val < train_min or cur_val > train_max),
            "days_since_last_occurrence": elapsed,
            "p_next_within_30d": round(1 - float(np.interp(30, grid, cond)), 3),
            "p_next_within_90d": round(1 - float(np.interp(90, grid, cond)), 3),
            "median_predicted_date": to_date(day_at(0.5)),
            "expected_window_start": to_date(day_at(0.75)),
            "expected_window_end": to_date(day_at(0.25)),
        })
    out = pd.DataFrame(rows).set_index("veh")
    out.columns = [f"{target_name}__{c}" for c in out.columns]
    return out


def run(target_name: str, fn, dtc: pd.DataFrame, roll: pd.DataFrame, horizon: pd.Timestamp,
       as_of: pd.Timestamp) -> pd.DataFrame | None:
    print("#" * 78)
    print(f"# {target_name}")
    print("#" * 78)
    gaps = build_gap_frame(dtc, fn, roll, horizon)
    n_events = int(gaps.event.sum())
    print(f"gap-rows: {len(gaps)}  (completed gaps/events: {n_events}, "
         f"open/censored: {int((~gaps.event).sum())}, chronic vehicles: {gaps.veh.nunique()})")
    if n_events < MIN_GAPS_FOR_CV:
        print(f"  too few recurrence events for this fault family -- skipping.\n")
        return None

    vehicles = list(gaps.veh.unique())
    train_pos, test_pos = train_test_split(
        np.arange(len(vehicles)), test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_veh = {vehicles[i] for i in train_pos}
    test_veh = {vehicles[i] for i in test_pos}
    train_gaps, test_gaps = gaps[gaps.veh.isin(train_veh)], gaps[gaps.veh.isin(test_veh)]

    if int(test_gaps.event.sum()) < MIN_TEST_EVENTS:
        print(f"  too few held-out recurrence events -- skipping.\n")
        return None

    Xtr = train_gaps[["roll_feat"]].values
    ytr = np.array(list(zip(train_gaps.event.values, train_gaps.duration.values)),
                   dtype=[("event", "?"), ("duration", "<f8")])
    model = CoxPHSurvivalAnalysis(alpha=0.5).fit(Xtr, ytr)

    Xte = test_gaps[["roll_feat"]].values
    yte = np.array(list(zip(test_gaps.event.values, test_gaps.duration.values)),
                   dtype=[("event", "?"), ("duration", "<f8")])
    fitted_concordance = concordance_index_censored(yte["event"], yte["duration"], model.predict(Xte))[0]
    baseline_concordance = concordance_index_censored(
        yte["event"], yte["duration"], test_gaps["roll_feat"].values)[0]

    print(f"  HELD-OUT concordance -- CoxPH(1-feat): {fitted_concordance:.3f}   "
         f"unfitted baseline: {baseline_concordance:.3f}   "
         f"({int(test_gaps.event.sum())} test events, {len(test_veh)} test vehicles)")
    if abs(fitted_concordance - baseline_concordance) < 1e-9:
        print(f"  (identical by construction -- concordance is rank-only, and a single-covariate Cox "
             f"model's risk score is a monotonic transform of that one covariate, so fitting can't "
             f"change the ranking here, only the calibration used for the actual dates below.)")

    # Gate on the FITTED model specifically, not whichever of the two happens
    # to be larger -- deploying the fitted model when the unfitted baseline
    # was actually the one that cleared the bar would ship dates from a model
    # that failed its own check (caught while building this: any_vcu_fault's
    # fitted model scored 0.250, worse than chance, while its unfitted
    # baseline scored 0.750 -- max() would have wrongly greenlit deployment).
    if fitted_concordance < MIN_CONCORDANCE:
        note = (f" (unfitted baseline alone reached {baseline_concordance:.3f} -- the ranking has "
                f"some signal, but there's no fitted hazard model to turn that into a date)"
                if baseline_concordance >= MIN_CONCORDANCE else "")
        print(f"  VERDICT: fitted model does not clear chance meaningfully ({fitted_concordance:.3f}) "
             f"-- recurrence timing is NOT reliably forecastable as a calendar date for this fault "
             f"family.{note} Reporting as a negative result, not shipping dates.\n")
        return None
    print(f"  VERDICT: recurrence timing IS forecastable (concordance {fitted_concordance:.3f}).\n")

    # refit on ALL gaps for deployment, same practice as every other model here
    Xall = gaps[["roll_feat"]].values
    yall = np.array(list(zip(gaps.event.values, gaps.duration.values)),
                    dtype=[("event", "?"), ("duration", "<f8")])
    final_model = CoxPHSurvivalAnalysis(alpha=0.5).fit(Xall, yall)

    out = deploy(target_name, fn, dtc, roll, final_model, as_of,
                train_min=gaps["roll_feat"].min(), train_max=gaps["roll_feat"].max())
    n_oor = int(out[f"{target_name}__beyond_training_range"].sum())
    print(f"=== TOP 10 SOONEST-EXPECTED RECURRENCE: {target_name.upper()} (as of {as_of.date()}) ===")
    print(out.sort_values(f"{target_name}__p_next_within_30d", ascending=False).head(10).to_string())
    if n_oor:
        print(f"  ({n_oor}/{len(out)} vehicles have a current covariate beyond the training range)")
    print()
    return out


def main() -> None:
    dtc = pd.read_csv(DTC_PATH)
    dtc["day"] = pd.to_datetime(dtc["day"])
    horizon = dtc["day"].max()

    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    as_of = daily["day"].max()

    print("building trailing rolling covariate (SOC imbalance, 30-day trailing mean)...")
    roll = build_rolling_feature(daily, "soc_spread_p95", ROLL_WINDOW_DAYS)
    print(f"  {len(roll)} (vehicle, day) rolling values built\n")

    results = []
    for target_name, fn in TARGETS.items():
        out = run(target_name, fn, dtc, roll, horizon, as_of)
        if out is not None:
            results.append(out)

    if not results:
        print("No fault family cleared the bar -- nothing written.")
        return

    combined = pd.concat(results, axis=1)
    combined.to_csv(OUTPUT_PATH)
    print(f"wrote {OUTPUT_PATH}  ({len(combined)} chronic vehicles x {len(combined.columns)} columns, "
         f"{len(results)} fault families)")


if __name__ == "__main__":
    main()
