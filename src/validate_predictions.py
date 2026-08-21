"""
Prospective validation -- does dtc_survival.py / dtc_recurrence.py's shipped
predictions, made from the DTC log through 2026-08-11, actually match what
real DTC data now shows through 2026-08-20?

WHY THIS IS DIFFERENT FROM EVERY OTHER VALIDATION IN THIS PROJECT
-----------------------------------------------------------------------
Every held-out test so far (dtc_survival.py's train/test split, the 5-seed
sweep in dtc_survival_timevarying.py) split the SAME historical window into
pieces. This is the first genuine prospective check in the project: the
predictions in outputs/19_ and outputs/23_ were written before this newer
DTC pull existed, so nothing here could leak backward into them.

CAVEAT, UP FRONT
-------------------
The new pull only extends the DTC log 9 days past the old horizon
(2026-08-11 -> 08-20). Most predicted windows in outputs/19_/23_ extend well
past Aug 20, so most vehicles are still right-censored under this check --
"hasn't happened yet" is not the same as "predicted wrong." Only vehicles
whose predicted window closes before Aug 20 get a real resolved answer;
everyone else is a partial, directional read. Treat this as an early signal,
repeat it as more DTC history accumulates, same discipline as every other
small-n caveat in this project.

    python validate_predictions.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import paths
import snapshot
from dtc_forecast import TARGETS

OLD_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
NEW_PATH = paths.DATA_PROCESSED / "dtc_summary_refresh.csv"

# Predictions are read from the newest FROZEN snapshot when one exists, and the
# horizon comes from that snapshot's own metadata rather than a constant here.
# outputs/19_ and outputs/23_ are rewritten in place by every pipeline run, so
# scoring them directly can silently mean scoring a model that has already been
# refitted on the data it is being validated against. snapshot.resolve()
# returns horizon=None when it falls back to those live files, which is the
# signal to warn instead of quietly reporting a prospective-looking number.
FIRST_OCC_PRED, _H1 = snapshot.resolve("19_dtc_survival_by_fault_type.csv")
RECUR_PRED, _H2 = snapshot.resolve("23_dtc_recurrence_by_fault_type.csv")

_SNAPSHOT_HORIZON = _H1 or _H2
OLD_HORIZON = (pd.Timestamp(_SNAPSHOT_HORIZON) if _SNAPSHOT_HORIZON
               else pd.Timestamp("2026-08-11"))


def load_dtc(path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["day"] = pd.to_datetime(d["day"])
    return d


def calibration_table(df: pd.DataFrame, prob_col: str, outcome_col: str) -> pd.DataFrame:
    d = df.dropna(subset=[prob_col]).copy()
    if len(d) < 8 or d[prob_col].nunique() < 2:
        return pd.DataFrame()
    d["tier"] = pd.qcut(d[prob_col], q=min(4, d[prob_col].nunique()), duplicates="drop")
    return d.groupby("tier", observed=True)[outcome_col].agg(["mean", "count"]).rename(
        columns={"mean": "actual_hit_rate", "count": "n_vehicles"})


def validate_first_occurrence(old: pd.DataFrame, new: pd.DataFrame, new_horizon: pd.Timestamp) -> None:
    print("=" * 78)
    print("FIRST-OCCURRENCE MODEL (dtc_survival.py) -- prospective check")
    print("=" * 78)
    if not FIRST_OCC_PRED.exists():
        print("  no predictions file found -- run dtc_survival.py first.\n")
        return
    preds = pd.read_csv(FIRST_OCC_PRED)

    for target, fn in TARGETS.items():
        col_p30 = f"{target}__p_within_30d"
        col_end = f"{target}__expected_window_end"
        if col_p30 not in preds.columns:
            continue

        old_occ = set(old[fn(old)].vehicle_number)
        new_occ = set(new[fn(new)].vehicle_number)
        at_risk = preds[~preds["veh"].isin(old_occ)][["veh", col_p30, col_end]].dropna(subset=[col_p30])
        at_risk = at_risk.copy()
        at_risk["actually_occurred"] = at_risk["veh"].isin(new_occ)
        at_risk["window_resolved"] = (
            at_risk[col_end].notna() & (pd.to_datetime(at_risk[col_end]) <= new_horizon))

        print(f"\n{target}: {len(at_risk)} vehicles still at-risk as of {OLD_HORIZON.date()}")
        print(f"  {int(at_risk.actually_occurred.sum())} got the fault for the first time by "
             f"{new_horizon.date()} ({(new_horizon-OLD_HORIZON).days}-day follow-up)")
        print(f"  {int(at_risk.window_resolved.sum())} had a predicted window that fully closed "
             f"within this follow-up -- only these are truly resolved, not still-censored")

        cal = calibration_table(at_risk, col_p30, "actually_occurred")
        if len(cal):
            print(f"  calibration by predicted p_within_30d (partial-window read, {(new_horizon-OLD_HORIZON).days}d only):")
            print(cal.to_string())


def validate_recurrence(old: pd.DataFrame, new: pd.DataFrame, new_horizon: pd.Timestamp) -> None:
    print("\n" + "=" * 78)
    print("RECURRENCE MODEL (dtc_recurrence.py) -- prospective check")
    print("=" * 78)
    if not RECUR_PRED.exists():
        print("  no predictions file found -- run dtc_recurrence.py first.\n")
        return
    preds = pd.read_csv(RECUR_PRED)

    for target, fn in TARGETS.items():
        col_p30 = f"{target}__p_next_within_30d"
        col_end = f"{target}__expected_window_end"
        if col_p30 not in preds.columns:
            continue

        new_occ_after = set(new[fn(new) & (new.day > OLD_HORIZON)].vehicle_number)
        sub = preds[["veh", col_p30, col_end]].dropna(subset=[col_p30]).copy()
        sub["recurred"] = sub["veh"].isin(new_occ_after)
        sub["window_resolved"] = (
            sub[col_end].notna() & (pd.to_datetime(sub[col_end]) <= new_horizon))

        print(f"\n{target}: {len(sub)} chronic vehicles with a recurrence prediction")
        print(f"  {int(sub.recurred.sum())} actually recurred by {new_horizon.date()} "
             f"({(new_horizon-OLD_HORIZON).days}-day follow-up)")
        print(f"  {int(sub.window_resolved.sum())} had a predicted window fully closed within this follow-up")

        cal = calibration_table(sub, col_p30, "recurred")
        if len(cal):
            print(f"  calibration by predicted p_next_within_30d:")
            print(cal.to_string())


def main() -> None:
    if not NEW_PATH.exists():
        print(f"{NEW_PATH} not found -- pull fresh DTC data first (dtc_summary.py).")
        return
    old = load_dtc(OLD_PATH)
    new = load_dtc(NEW_PATH)
    new_horizon = new["day"].max()

    if _SNAPSHOT_HORIZON:
        print(f"scoring FROZEN snapshot: {FIRST_OCC_PRED.parent.name}  "
              f"(predictions immutable since they were written)")
    else:
        print("WARNING: no frozen snapshot found -- scoring outputs/ directly.\n"
              "         Those files are rewritten by every pipeline run, so if "
              "any model has\n"
              "         been re-fitted since the predictions were made, what "
              "follows is a\n"
              "         backtest, not a prospective check. Run "
              "`python src/snapshot.py --freeze`\n"
              "         after each pipeline run to make this check trustworthy.\n")

    print(f"OLD data (basis for shipped predictions): through {OLD_HORIZON.date()}")
    print(f"NEW data (ground truth to check against): through {new_horizon.date()}  "
         f"({(new_horizon-OLD_HORIZON).days} genuinely new days)\n")

    validate_first_occurrence(old, new, new_horizon)
    validate_recurrence(old, new, new_horizon)


if __name__ == "__main__":
    main()
