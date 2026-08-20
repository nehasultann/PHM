"""
Time-varying-covariate hazard model for DTC fault forecasting -- lets each
vehicle's risk factor (SOC imbalance) update week by week instead of being
frozen at one pre-origin snapshot the way dtc_survival.py's Cox models are.

WHY THIS, NOT A CYCLE-LEVEL / ROW-PER-DAY MODEL
----------------------------------------------------
Phase 1 of this project already tried "more rows" once -- 31,539 vehicle-day
rows predicting a next-14-day ticket -- and it made things WORSE (README
S6.1): the extra rows didn't add independent information, they multiplied
noise from a target (human-filed tickets) dominated by reporting/staffing
behaviour, not battery physics. This is deliberately NOT that:

  * the target is the same real, machine-raised DTC event dtc_survival.py
    already validates -- not a noisy human ticket
  * the interval is WEEKLY, not daily, to damp exactly the kind of
    day-to-day noise that sank Phase 1
  * the covariate stays low-parameter (1 physics feature + 1 time term) --
    this project's own repeated finding is that low-parameter wins at this
    sample size, and that doesn't change just because the covariate is now
    time-varying
  * vehicles are split into train/test BEFORE the panel is built, so no
    row from a test vehicle's week 3 ever leaks into training -- the exact
    risk your advisor's note correctly flagged

METHOD -- discrete-time hazard via pooled logistic regression
------------------------------------------------------------------
Standard technique (Singer & Willett's "person-period" method): reshape each
vehicle's at-risk time into one row per week, with that week's TRAILING
30-day rolling mean of SOC imbalance as the covariate and a 0/1 flag for
"did the event happen in this week." A plain logistic regression on that
table is mathematically the discrete-time equivalent of a Cox model with
time-varying covariates -- no new dependency (lifelines isn't needed;
ordinary sklearn LogisticRegression does this correctly), consistent with
this project's low-variance-first preference.

HONEST COMPARISON, NOT AN ASSUMED WIN
------------------------------------------
Scored against the exact same (event, duration) pairs and the exact same
train/test vehicle split as a plain FIXED-covariate Physics-Cox model (the
winner in dtc_survival.py for 3 of 4 forecastable fault families), refit
here from scratch on the identical split so the comparison is apples to
apples. Whichever wins is reported -- this project's pattern so far has been
that added complexity usually doesn't, and there's no reason to assume this
is the exception without checking.

    python dtc_survival_timevarying.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

import paths
import vehicle_risk as vr
from dtc_forecast import TARGETS, DTC_PATH
from dtc_survival import ORIGIN, TEST_SIZE, PHYSICS_BASELINE_COL, build_survival_frame, survival_curve_to_dates

INTERVAL_DAYS = 7        # weekly -- coarse enough to damp day-to-day noise (see module docstring)
ROLL_WINDOW_DAYS = 30    # trailing window for the time-varying covariate
MIN_EVENTS_FOR_CV = 15
PREDICTION_HORIZON_DAYS = 120   # how far forward to project once deployed

# Confirmed by the 5-seed robustness sweep below (see run()) -- these two, and
# ONLY these two, showed a consistent held-out win for the time-varying model
# (any_bms_fault +0.057 +/- 0.016, charging_current_alarm +0.040 +/- 0.036,
# both with the mean clearing its own spread across 5 splits). cell_balance_alarm
# looked like a win on a single split but collapsed on the robustness sweep
# (one seed dropped to 0.288, worse than chance) -- that was noise, not signal,
# and is deliberately NOT included here. any_critical_fault and any_vcu_fault
# showed no consistent winner either way. Update this set only after re-running
# the sweep, not by eyeballing a single run.
TIME_VARYING_TARGETS = {"any_bms_fault", "charging_current_alarm"}


def build_rolling_feature(daily: pd.DataFrame, col: str, window_days: int) -> pd.DataFrame:
    """Trailing `window_days`-day mean of `col`, per vehicle, evaluated at
    each day the vehicle has telemetry -- shifted by one day so a value at
    day t only ever uses [t-window_days, t-1], never day t itself."""
    d = daily[["veh", "day", col]].dropna(subset=[col]).sort_values(["veh", "day"]).copy()
    out = []
    for veh, g in d.groupby("veh"):
        g = g.set_index("day")
        roll = g[col].rolling(f"{window_days}D", min_periods=5).mean().shift(1)
        out.append(pd.DataFrame({"veh": veh, "day": roll.index, "roll": roll.values}))
    return pd.concat(out, ignore_index=True).dropna(subset=["roll"])


def lookup_asof(roll: pd.DataFrame, veh: str, target_day: pd.Timestamp) -> float | None:
    g = roll[(roll.veh == veh) & (roll.day <= target_day)]
    if g.empty:
        return None
    return float(g.loc[g.day.idxmax(), "roll"])


def build_panel(frame: pd.DataFrame, roll: pd.DataFrame, at_risk_only: bool,
                horizon_days: int) -> pd.DataFrame:
    """One row per (vehicle, interval). `at_risk_only=True` stops each
    vehicle's rows at its own event/censor time (for fitting -- a vehicle
    isn't at risk of a FIRST occurrence after it's already had one).
    `at_risk_only=False` walks every vehicle through the full horizon
    regardless of outcome (for scoring a full survival curve)."""
    roll_idx = roll.set_index(["veh", "day"]).sort_index()
    rows = []
    for veh, r in frame.iterrows():
        stop_days = int(r.duration) if at_risk_only else horizon_days
        n_intervals = stop_days // INTERVAL_DAYS + 1
        for i in range(n_intervals):
            start = i * INTERVAL_DAYS
            if at_risk_only and start > r.duration:
                break
            day = ORIGIN + pd.Timedelta(days=start)
            sub = roll[(roll.veh == veh) & (roll.day <= day)]
            if sub.empty:
                continue
            val = sub.loc[sub.day.idxmax(), "roll"]
            event_here = at_risk_only and r.event and (start <= r.duration < start + INTERVAL_DAYS)
            rows.append({"veh": veh, "interval": i, "day": day,
                        "roll_feat": val, "event_flag": int(event_here)})
    return pd.DataFrame(rows)


def score_vehicle_curve(model: LogisticRegression, panel_full: pd.DataFrame,
                        veh: str) -> dict:
    g = panel_full[panel_full.veh == veh].sort_values("interval")
    if g.empty:
        return {"median_day": None, "p30": 0.0, "p90": 0.0, "risk_score": 0.0}
    X = g[["roll_feat", "interval"]].values
    hazard = model.predict_proba(X)[:, 1]
    surv = np.cumprod(1 - hazard)
    days = (g["interval"].values * INTERVAL_DAYS).astype(float)
    below_half = np.where(surv <= 0.5)[0]
    median_day = float(days[below_half[0]]) if len(below_half) else None
    p30 = float(1 - np.interp(30, days, surv, left=1.0, right=surv[-1]))
    p90 = float(1 - np.interp(90, days, surv, left=1.0, right=surv[-1]))
    risk_score = float(1 - surv[-1])   # cumulative predicted failure prob by end of horizon
    return {"median_day": median_day, "p30": p30, "p90": p90, "risk_score": risk_score}


SEEDS = [42, 7, 123, 2024, 555]   # multiple splits -- a single 46-vehicle holdout is too noisy to trust alone


def one_split(frame: pd.DataFrame, roll: pd.DataFrame, horizon_days: int,
             seed: int) -> tuple[float, float] | None:
    train_pos, test_pos = train_test_split(
        np.arange(len(frame)), test_size=TEST_SIZE, random_state=seed,
        stratify=frame["event"].values)
    train_frame, test_frame = frame.iloc[train_pos], frame.iloc[test_pos]

    phys_col = PHYSICS_BASELINE_COL
    Xtr = train_frame[[phys_col]].fillna(train_frame[phys_col].median())
    ytr = np.array(list(zip(train_frame.event.values, train_frame.duration.values)),
                   dtype=[("event", "?"), ("duration", "<f8")])
    fixed_model = CoxPHSurvivalAnalysis(alpha=0.5).fit(Xtr, ytr)
    Xte = test_frame[[phys_col]].fillna(Xtr.median())
    yte = np.array(list(zip(test_frame.event.values, test_frame.duration.values)),
                   dtype=[("event", "?"), ("duration", "<f8")])
    fixed_pred = fixed_model.predict(Xte)
    fixed_concordance = concordance_index_censored(yte["event"], yte["duration"], fixed_pred)[0]

    train_panel = build_panel(train_frame, roll, at_risk_only=True, horizon_days=horizon_days)
    if train_panel.empty or train_panel.event_flag.sum() < 5:
        return None
    tv_model = LogisticRegression(max_iter=1000).fit(
        train_panel[["roll_feat", "interval"]].values, train_panel["event_flag"].values)

    test_panel_full = build_panel(test_frame, roll, at_risk_only=False, horizon_days=horizon_days)
    tv_scores = {veh: score_vehicle_curve(tv_model, test_panel_full, veh) for veh in test_frame.index}
    tv_risk = np.array([tv_scores[v]["risk_score"] for v in test_frame.index])
    tv_concordance = concordance_index_censored(yte["event"], yte["duration"], tv_risk)[0]
    return fixed_concordance, tv_concordance


def run(target_name: str, fn, dtc: pd.DataFrame, daily: pd.DataFrame, roll: pd.DataFrame,
       horizon: pd.Timestamp) -> None:
    print("#" * 78)
    print(f"# {target_name}")
    print("#" * 78)
    frame = build_survival_frame(dtc, daily, fn, horizon)
    if int(frame.event.sum()) < MIN_EVENTS_FOR_CV:
        print(f"  Only {int(frame.event.sum())} events -- skipping.\n")
        return
    horizon_days = int((horizon - ORIGIN).days)

    fixed_scores, tv_scores = [], []
    for seed in SEEDS:
        result = one_split(frame, roll, horizon_days, seed)
        if result is None:
            continue
        f, t = result
        fixed_scores.append(f)
        tv_scores.append(t)
        print(f"  seed {seed:5d}  fixed={f:.3f}  time-varying={t:.3f}  delta={t-f:+.3f}")

    if len(fixed_scores) < 3:
        print(f"  too few usable splits ({len(fixed_scores)}/{len(SEEDS)}) -- skipping verdict.\n")
        return

    fixed_arr, tv_arr = np.array(fixed_scores), np.array(tv_scores)
    deltas = tv_arr - fixed_arr
    print(f"\n  Fixed-covariate Physics-Cox   {fixed_arr.mean():.3f} +/- {fixed_arr.std():.3f}  "
         f"({len(fixed_arr)} splits)")
    print(f"  Time-varying discrete hazard  {tv_arr.mean():.3f} +/- {tv_arr.std():.3f}  ({len(tv_arr)} splits)")
    print(f"  delta (time-varying - fixed)  {deltas.mean():+.3f} +/- {deltas.std():.3f}")
    # a real, consistent win needs the delta's mean to clear its own spread, not just be positive
    if deltas.mean() > 0.02 and deltas.mean() > deltas.std():
        print(f"  VERDICT: time-varying wins consistently across splits -- adopt for this target.\n")
    elif deltas.mean() < -0.02 and abs(deltas.mean()) > deltas.std():
        print(f"  VERDICT: fixed-covariate wins consistently across splits -- keep the simpler model.\n")
    else:
        print(f"  VERDICT: no consistent winner -- the single-split result was mostly noise, "
             f"keep the simpler fixed-covariate model as the default.\n")


class _Curve:
    """Minimal stand-in for sksurv's StepFunction so survival_curve_to_dates
    (written for scikit-survival's predict_survival_function output) can be
    reused unchanged here -- it only ever calls sf(sf.x)."""
    def __init__(self, x: np.ndarray, probs: np.ndarray):
        self.x = x
        self._probs = probs

    def __call__(self, _x: np.ndarray) -> np.ndarray:
        return self._probs


def deploy(target_name: str, fn, dtc: pd.DataFrame, daily: pd.DataFrame, roll: pd.DataFrame,
          horizon: pd.Timestamp, as_of: pd.Timestamp) -> pd.DataFrame | None:
    """Refit on ALL vehicles (train+test) and project forward from `as_of` --
    the deployed model, used only for the targets the robustness sweep in
    run() actually confirmed (TIME_VARYING_TARGETS)."""
    frame = build_survival_frame(dtc, daily, fn, horizon)
    if int(frame.event.sum()) < MIN_EVENTS_FOR_CV:
        return None
    horizon_days = int((horizon - ORIGIN).days)

    panel = build_panel(frame, roll, at_risk_only=True, horizon_days=horizon_days)
    if panel.empty or panel.event_flag.sum() < 5:
        return None
    model = LogisticRegression(max_iter=1000).fit(
        panel[["roll_feat", "interval"]].values, panel["event_flag"].values)
    train_roll_min, train_roll_max = panel["roll_feat"].min(), panel["roll_feat"].max()

    # "interval" continues the SAME clock the model was trained on (weeks
    # since ORIGIN) rather than resetting to 0 at as_of -- as_of sits right
    # at the edge of the training window (~73 days in), so projecting
    # PREDICTION_HORIZON_DAYS further forward is, by construction, an
    # extrapolation in the interval/time-trend term for every vehicle. That
    # is a real limitation, not hidden: flagged once here rather than as a
    # per-vehicle column, since it applies uniformly.
    as_of_interval = int((as_of - ORIGIN).days) // INTERVAL_DAYS
    n_future = PREDICTION_HORIZON_DAYS // INTERVAL_DAYS
    intervals = np.arange(as_of_interval, as_of_interval + n_future + 1)
    days_from_asof = ((intervals - as_of_interval) * INTERVAL_DAYS).astype(float)

    rows = []
    n_covariate_oor = 0
    for veh in frame.index:
        last_val = lookup_asof(roll, veh, as_of)
        if last_val is None:
            continue
        # covariate held at its most-recent trailing value going forward --
        # no future telemetry exists to compute a future rolling mean with
        oor = bool(last_val < train_roll_min or last_val > train_roll_max)
        n_covariate_oor += oor
        X = np.column_stack([np.full(len(intervals), last_val), intervals])
        hazard = model.predict_proba(X)[:, 1]
        surv = np.cumprod(1 - hazard)
        row = {"veh": veh, "beyond_training_range": oor}
        row.update(survival_curve_to_dates(_Curve(days_from_asof, surv), as_of))
        rows.append(row)

    out = pd.DataFrame(rows).set_index("veh")
    out.columns = [f"{target_name}__{c}" for c in out.columns]
    out = out.sort_values(f"{target_name}__p_within_30d", ascending=False)
    print(f"  [time-varying, deployed] {target_name}: {len(out)} vehicles scored, "
         f"as-of {as_of.date()}, {n_covariate_oor} with an out-of-range covariate "
         f"(the interval/time-trend term is extrapolated for ALL of them -- "
         f"as_of sits at the edge of the {horizon_days}-day training window)")
    return out


def main() -> None:
    dtc = pd.read_csv(DTC_PATH)
    dtc["day"] = pd.to_datetime(dtc["day"])
    horizon = dtc["day"].max()

    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20

    print("building trailing rolling covariate (SOC imbalance, 30-day trailing mean)...")
    roll = build_rolling_feature(daily, "soc_spread_p95", ROLL_WINDOW_DAYS)
    print(f"  {len(roll)} (vehicle, day) rolling values built\n")

    for target_name, fn in TARGETS.items():
        run(target_name, fn, dtc, daily, roll, horizon)


if __name__ == "__main__":
    main()
