"""
Fleet Risk & Maintenance Report -- the action-oriented deliverable.

Different purpose from export_excel.py (which dumps every analysis result for
the technical record). This is meant to be opened by someone who needs to
decide what to inspect this week and what to look for when they get there.
Five sheets, in the order a reader actually needs them:

    1. Read Me              what this is, how to read the other sheets
    2. Vehicle Watchlist     ranked, with a specific recommended action per vehicle
    3. Upcoming Fault Risk   FORWARD-LOOKING: telemetry from Feb-May forecasting
                             which specific fault each vehicle is heading toward,
                             months ahead (dtc_forecast.py). Run that script first.
    4. Fault Playbook        what CAN go wrong -- every fault type, cause, precaution
    5. Fault History         what HAS gone wrong -- the real, dated fault record

WHERE THE "WHAT TO DO" TEXT COMES FROM
---------------------------------------
Two sources, blended:
  * dtc_summary.csv's own `causes` field -- the vehicle ECU's own stated cause
    for each code (e.g. "Motor overheating", "Broken CAN wire or connector").
  * The maintenance ticket log's `cause`/`solution`/`preventive_measures` text
    -- real, documented fixes this fleet's own team has already performed
    (e.g. thermal_runaway -> "Coolant level was low" -> "Topped up 5 litres,
    performed bleeding" -> "Check BCS frequently"). Matched to DTC systems by
    keyword, since the two logs use different taxonomies.

Precaution text for codes with no ticket-log match (mostly BMS safety faults --
contactor adhesion, precharge -- which are too rare and too serious to have
accumulated a ticket history) is written from the DTC's own cause field plus
what the fault physically implies. These are marked "no local repair history
yet" in the playbook so that distinction is never hidden.

    python export_fleet_report.py
"""

from __future__ import annotations

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

import paths

OUT_PATH = paths.OUTPUTS / "15_Fleet_Risk_Report.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(color="FFFFFF", bold=True)
TITLE_FONT = Font(bold=True, size=14)
SECTION_FONT = Font(bold=True, size=12, color="1F4E78")
BODY_WRAP = Alignment(wrap_text=True, vertical="top")

BAND_FILL = {
    "critical": PatternFill("solid", fgColor="F8CBAD"),
    "serious": PatternFill("solid", fgColor="FCE4D6"),
    "watch": PatternFill("solid", fgColor="FFF2CC"),
    "ok": PatternFill("solid", fgColor="E2EFDA"),
}
URGENCY_FILL = {
    "ACT NOW": PatternFill("solid", fgColor="FF6B6B"),
    "Inspect this week": PatternFill("solid", fgColor="FFD166"),
    "Routine check": PatternFill("solid", fgColor="E2EFDA"),
}
SEVERITY_FILL = {
    "Critical": PatternFill("solid", fgColor="F8CBAD"),
    "High": PatternFill("solid", fgColor="FFF2CC"),
    "Medium": PatternFill("solid", fgColor="E2EFDA"),
}


# --------------------------------------------------------------------------- #
# 1. THE FAULT PLAYBOOK -- what can go wrong, and the precaution for each
# --------------------------------------------------------------------------- #
# code: (urgency, precaution, ticket_alarm_type_match_or_None)
# Urgency follows DTC severity: Critical->ACT NOW, High->Inspect this week,
# Medium->Routine check. Precaution blends the DTC's own `causes` field with
# real documented fixes from the maintenance log where the alarm types line up.
PLAYBOOK_PRECAUTIONS = {
    "90.91": ("Inspect this week",
             "Check motor cooling airflow and fan operation; verify load/duty cycle "
             "isn't exceeding rating; inspect for winding insulation degradation on "
             "recurrence. Fleet-wide code (98% of vehicles) -- also worth checking "
             "whether the trigger threshold itself needs recalibration."),
    "99.95": ("Routine check",
             "Check coolant pump wiring harness and CAN connector for corrosion or "
             "looseness. Local fleet history: low BCS coolant/gas level is the "
             "documented root cause behind most cooling-related faults on this "
             "fleet -- check BCS gas level first."),
    "95.94": ("Routine check",
             "Check pack SOC before running HVAC; verify DC-DC converter output; "
             "inspect HV bus wiring for voltage drop under HVAC load."),
    "99.93": ("Routine check",
             "Inspect AC compressor clutch/motor and relay wiring; check refrigerant "
             "charge level."),
    "93.98": ("ACT NOW",
             "Inspect charger output calibration and charging cable/connector "
             "condition; verify BMS charge-current limit matches charger spec. "
             "Critical severity -- BMS has already stopped charging as a protective "
             "action; do not override without inspection."),
    "83.98": ("ACT NOW",
             "Same as Pack A Charging Current Alarm (93.98), Pack B. Inspect "
             "charger output and BMS charge-current limit for this pack specifically."),
    "77.97": ("ACT NOW",
             "Local fleet history: low BCS coolant/gas level is the documented root "
             "cause of overheating faults on this fleet -- check BCS gas level and "
             "coolant circulation for Pack C specifically. Verified fix on this "
             "fleet: top up coolant, bleed the system, confirm temperature drops."),
    "71.87": ("Inspect this week",
             "Inspect the cell-balancing circuit/board for this pack; check for one "
             "weak or degraded cell group with a cell-level voltage diagnostic. "
             "Preventive practice on this fleet: avoid overcharging and deep "
             "discharge, follow the recommended charge schedule."),
    "91.87": ("Inspect this week", "Same as Pack C Battery Balance Alarm (71.87), Pack A."),
    "81.87": ("Inspect this week", "Same as Pack C Battery Balance Alarm (71.87), Pack B."),
    "81.98": ("ACT NOW",
             "Inspect the precharge resistor and relay circuit for high-resistance "
             "connections before the main contactor closes. Safety-critical -- do "
             "not force contactor closure. No local repair history yet on this "
             "fleet; treat as new until an RCA is logged."),
    "91.98": ("ACT NOW", "Same as Pack B Pre-charging Alarm (81.98), Pack A."),
    "81.91": ("ACT NOW",
             "Contactor adhesion = the relay is suspected STUCK CLOSED. Do not "
             "operate the vehicle until the contactor is mechanically verified free; "
             "replace if welded. Safety-critical. No local repair history yet on "
             "this fleet."),
    "91.91": ("ACT NOW", "Same as Pack B Contactor Adhesion Fault (81.91), Pack A."),
    "71.91": ("ACT NOW", "Same as Pack B Contactor Adhesion Fault (81.91), Pack C."),
    "99.94": ("Routine check",
             "Check coolant reservoir level and inspect for leaks in the cooling "
             "loop; verify the pump inlet isn't blocked (dry-run protection tripped)."),
    "99.01": ("Inspect this week",
             "Inspect CAN bus wiring harness routing for chafing or damage; check "
             "connector pins for corrosion; verify termination resistors."),
    "99.02": ("Inspect this week", "Same as CAN Bus 1 Line Open (99.01) -- short circuit variant."),
    "99.04": ("Inspect this week", "Same as CAN Bus 1 Line Open (99.01) -- Bus 2."),
    "99.05": ("Inspect this week", "Same as CAN Bus 1 Line Open (99.01) -- Bus 3."),
    "95.95": ("Routine check",
             "Check charging-system voltage regulation; inspect pump controller for "
             "voltage-spike protection."),
    "89.95": ("Inspect this week",
             "Inspect the charger-to-BMS communication link and connector for Pack B."),
    "85.94": ("ACT NOW",
             "Check for excessive idle/parasitic discharge; inspect for a weak cell "
             "group in Pack B; verify the vehicle isn't left in a high-drain state "
             "when parked."),
}

TICKET_MATCH = {  # dtc system/subsystem keyword -> maintenance-log alarm_type to pull real RCA from
    "Coolant Pump": "temperature_overheating",
    "Pack C - Thermal": "thermal_runaway",
    "Cell Balancing": "cell_imbalance",
}


def build_playbook(dtc: pd.DataFrame, tickets: pd.DataFrame) -> pd.DataFrame:
    agg = (dtc.groupby(["dtc_code", "description", "system", "subsystem", "severity"])
              .agg(fleet_occurrences=("vehicle_number", "size"),
                   vehicles_affected=("vehicle_number", "nunique"),
                   symptom=("symptoms", "first"),
                   ecu_stated_cause=("causes", "first"))
              .reset_index())
    agg["dtc_code"] = agg["dtc_code"].astype(str)

    rows = []
    for _, r in agg.iterrows():
        urgency, precaution = PLAYBOOK_PRECAUTIONS.get(
            r.dtc_code, ("Routine check",
                        f"No documented local fix yet. ECU-stated cause: {r.ecu_stated_cause}. "
                        "Log an RCA the next time this fires."))
        rows.append({
            "DTC Code": r.dtc_code, "Fault": r.description, "System": r.system,
            "Subsystem": r.subsystem, "Severity": r.severity, "Urgency": urgency,
            "Symptom": str(r.symptom).strip("[]").replace("'", ""),
            "ECU-Stated Cause": str(r.ecu_stated_cause).strip("[]").replace("'", ""),
            "Fleet Occurrences (2.5mo)": r.fleet_occurrences,
            "Vehicles Affected": r.vehicles_affected,
            "Recommended Precaution / Action": precaution,
        })

    # append the maintenance-log-only categories that have no DTC code equivalent
    # but real, well-documented fleet history worth keeping visible
    for alarm_type, urgency in [("insulation_failure", "ACT NOW"),
                                ("voltage_imbalance", "Inspect this week")]:
        sub = tickets[tickets.alarm_type.eq(alarm_type) & tickets.solution.notna()]
        if sub.empty:
            continue
        example = sub.iloc[0]
        rows.append({
            "DTC Code": "(ticket log)", "Fault": alarm_type.replace("_", " ").title(),
            "System": "BMS", "Subsystem": "-", "Severity": "Critical" if urgency == "ACT NOW" else "High",
            "Urgency": urgency, "Symptom": str(example.get("issue", ""))[:150],
            "ECU-Stated Cause": str(example.get("cause", ""))[:200],
            "Fleet Occurrences (2.5mo)": len(sub), "Vehicles Affected": sub.vehicle_number.nunique(),
            "Recommended Precaution / Action":
                (str(example.get("preventive_measures", "")) or str(example.get("solution", "")))[:300],
        })

    out = pd.DataFrame(rows).sort_values(
        ["Urgency", "Fleet Occurrences (2.5mo)"],
        key=lambda s: s.map({"ACT NOW": 0, "Inspect this week": 1, "Routine check": 2})
                     if s.name == "Urgency" else s,
        ascending=[True, False])
    return out


# --------------------------------------------------------------------------- #
# 2. VEHICLE WATCHLIST -- ranked, with a specific recommended action
# --------------------------------------------------------------------------- #
#
# Urgency is RECENCY-AWARE, not just severity-based. A Critical DTC that fired
# once 70 days ago and never recurred is not the same situation as one that
# fired yesterday -- flagging both identically as "ACT NOW" trains the reader
# to ignore the label. Checked on this data before shipping: of 94 vehicles
# with at least one Critical DTC in the 2.5-month window, only 38 had one in
# the last 7 days and 57 in the last 30 -- the rest would have been false
# urgency. RECENT_DAYS is the cutoff that keeps "ACT NOW" meaning "now".
RECENT_DAYS = 14
STALE_DOWNGRADE_DAYS = 45   # even a recent-ish Critical this old reads as likely resolved

BREAKDOWN_PATH = paths.DATA_PROCESSED / "breakdown_events.csv"
# telemetry-relevant config: the only one of the three survival_model.py runs
# that beat chance (concordance 0.646, Random Survival Forest, 23 events /
# 92 vehicles). "Any breakdown" (incl. tyre/accident/steering) scored 0.534 --
# indistinguishable from chance, so it is deliberately NOT used here. See
# README.md S:10B for the full three-way comparison.
SURVIVAL_PATH = paths.OUTPUTS / "14_survival_rul_telemetry_relevant_breakdowns_only__hv_b.csv"


def recommend_action(row: pd.Series, playbook: pd.DataFrame, as_of: pd.Timestamp) -> tuple[str, str]:
    """Pick the single most urgent, most relevant, most RECENT real fault."""
    codes = row.get("_codes", [])
    last_seen = row.get("_last_seen_by_code", {})
    if codes:
        cand = playbook[playbook["DTC Code"].isin(codes)].copy()
        if len(cand):
            cand["_days_since"] = cand["DTC Code"].map(
                lambda c: (as_of - last_seen.get(c, as_of)).days if c in last_seen else 9999)
            # effective urgency downgrades if the fault hasn't recurred recently --
            # baseline severity still breaks ties among equally-recent faults
            urgency_rank = {"ACT NOW": 0, "Inspect this week": 1, "Routine check": 2}
            cand["_eff_rank"] = cand.apply(
                lambda r: urgency_rank[r["Urgency"]] if r["_days_since"] <= RECENT_DAYS
                else (urgency_rank[r["Urgency"]] + 1 if r["_days_since"] <= STALE_DOWNGRADE_DAYS
                      else urgency_rank["Routine check"]),
                axis=1)
            cand = cand.sort_values(["_eff_rank", "_days_since"], ascending=[True, True])
            top = cand.iloc[0]
            eff_urgency = {0: "ACT NOW", 1: "Inspect this week", 2: "Routine check"}[
                min(top["_eff_rank"], 2)]
            recency_note = (f" (last seen {int(top['_days_since'])}d ago)"
                            if top["_days_since"] < 9999 else "")
            return eff_urgency, f"[{top['Fault']}]{recency_note} {top['Recommended Precaution / Action']}"

    # no real DTC on file -- fall back to the stress-index driver
    why = str(row.get("why", ""))
    if "cooling gradient" in why or "heat rejection" in why:
        return ("Routine check", "No fault code on file yet, but telemetry shows a cooling "
                                 "gradient/heat-rejection anomaly. Check BCS gas level and "
                                 "coolant circulation pre-emptively.")
    if "SOC imbalance" in why:
        return ("Routine check", "No fault code on file yet, but telemetry shows SOC imbalance "
                                 "between packs. Schedule a cell-balancing check.")
    if "thermal dose" in why or "above 41C" in why:
        return ("Routine check", "No fault code on file yet, but telemetry shows elevated "
                                 "thermal exposure. Monitor; inspect if it persists.")
    return ("Routine check", "Elevated composite risk score; no single dominant driver. "
                             "Include in next routine inspection round.")


def load_breakdown_summary() -> pd.DataFrame | None:
    """Per-vehicle real breakdown history from the depot logs (breakdown_ingest.py)."""
    if not BREAKDOWN_PATH.exists():
        print(f"  [skip] {BREAKDOWN_PATH.name} not found -- run breakdown_ingest.py first")
        return None
    bd = pd.read_csv(BREAKDOWN_PATH, parse_dates=["date"])
    as_of = bd["date"].max()
    g = (bd.groupby("vehicle")
           .agg(breakdowns_logged=("date", "size"),
                most_recent_breakdown=("date", "max"),
                total_downtime_hours=("downtime_hours", "sum"),
                breakdown_categories=("fault_category", lambda s: ", ".join(sorted(set(s.dropna())))))
           .reset_index().rename(columns={"vehicle": "veh"}))
    g["days_since_last_breakdown"] = (as_of - g["most_recent_breakdown"]).dt.days
    g["total_downtime_hours"] = g["total_downtime_hours"].round(1)
    return g


def load_survival_scores() -> pd.DataFrame | None:
    """Per-vehicle RUL from the validated survival model (telemetry-relevant events only)."""
    if not SURVIVAL_PATH.exists():
        print(f"  [skip] {SURVIVAL_PATH.name} not found -- run survival_model.py first")
        return None
    sv = pd.read_csv(SURVIVAL_PATH)
    return sv.rename(columns={
        "veh": "veh",
        "median_days_to_breakdown": "Median Days to Breakdown (survival model)",
        "p_breakdown_within_30d": "P(breakdown ≤ 30d)",
        "p_breakdown_within_90d": "P(breakdown ≤ 90d)",
    })


def build_watchlist(stress: pd.DataFrame, dtc: pd.DataFrame, playbook: pd.DataFrame,
                    breakdowns: pd.DataFrame | None = None,
                    survival: pd.DataFrame | None = None) -> pd.DataFrame:
    dtc = dtc.copy()
    dtc["dtc_code"] = dtc["dtc_code"].astype(str)
    dtc["_last_naive"] = dtc["last_occurrence"].dt.tz_localize(None)
    as_of = dtc["_last_naive"].max()

    fault_summary = (dtc.groupby("vehicle_number")
                        .agg(real_faults_logged=("dtc_code", "size"),
                             critical_faults_logged=("severity", lambda s: (s == "Critical").sum()),
                             systems_affected=("system", lambda s: ", ".join(sorted(set(s)))),
                             worst_fault=("description", lambda s: s.value_counts().idxmax()),
                             most_recent_fault=("_last_naive", "max"))
                        .reset_index().rename(columns={"vehicle_number": "veh"}))
    fault_summary["days_since_last_fault"] = (as_of - fault_summary["most_recent_fault"]).dt.days

    codes_per_veh = dtc.groupby("vehicle_number")["dtc_code"].apply(
        lambda s: [str(c) for c in s.unique()]).rename("_codes")
    fault_summary = fault_summary.merge(
        codes_per_veh.reset_index().rename(columns={"vehicle_number": "veh"}), on="veh", how="left")

    # last_seen per (vehicle, code) -- what recommend_action needs to judge recency
    last_by_code = (dtc.groupby(["vehicle_number", "dtc_code"])["_last_naive"].max()
                       .reset_index())
    last_seen_map = (last_by_code.groupby("vehicle_number")
                     .apply(lambda g: dict(zip(g.dtc_code, g._last_naive)), include_groups=False)
                     .rename("_last_seen_by_code"))
    fault_summary = fault_summary.merge(
        last_seen_map.reset_index().rename(columns={"vehicle_number": "veh"}), on="veh", how="left")

    d = stress.merge(fault_summary, on="veh", how="left")
    d["real_faults_logged"] = d["real_faults_logged"].fillna(0).astype(int)
    d["critical_faults_logged"] = d["critical_faults_logged"].fillna(0).astype(int)
    d["_last_seen_by_code"] = d["_last_seen_by_code"].apply(lambda v: v if isinstance(v, dict) else {})
    d["systems_affected"] = d["systems_affected"].fillna("(none logged)")
    d["worst_fault"] = d["worst_fault"].fillna("(none logged)")
    d["_codes"] = d["_codes"].apply(lambda v: v if isinstance(v, list) else [])

    urgency_action = d.apply(lambda r: recommend_action(r, playbook, as_of), axis=1)
    d["Urgency"] = [u for u, _ in urgency_action]
    d["Recommended Action"] = [a for _, a in urgency_action]
    d["days_since_last_fault"] = d["days_since_last_fault"].apply(
        lambda v: int(v) if pd.notna(v) else None)

    # -- real breakdown history (ground truth, not telemetry inference) --
    if breakdowns is not None:
        d = d.merge(breakdowns, on="veh", how="left")
        d["breakdowns_logged"] = d["breakdowns_logged"].fillna(0).astype(int)
        # a real breakdown this recent outranks a stale DTC -- it already happened.
        # Urgency only ever moves UP here, never down, and never overrides an
        # existing ACT NOW (that's reserved for safety-critical DTCs).
        urgency_rank = {"ACT NOW": 0, "Inspect this week": 1, "Routine check": 2}
        recent_bd = d["days_since_last_breakdown"].notna() & (d["days_since_last_breakdown"] <= RECENT_DAYS)
        bump = recent_bd & (d["Urgency"] == "Routine check")
        d.loc[bump, "Urgency"] = "Inspect this week"
        d.loc[recent_bd, "Recommended Action"] = (
            "REAL BREAKDOWN " + d.loc[recent_bd, "days_since_last_breakdown"].astype(int).astype(str)
            + "d ago (" + d.loc[recent_bd, "breakdown_categories"].fillna("uncategorised") + "). "
            "Verify the repair held before returning to full duty. | " + d.loc[recent_bd, "Recommended Action"])
    else:
        d["breakdowns_logged"] = 0
        d["days_since_last_breakdown"] = pd.NA
        d["total_downtime_hours"] = pd.NA

    # -- survival-model RUL (validated only for telemetry-relevant breakdowns;
    # NaN for vehicles outside the 92-vehicle model population -- see Read Me) --
    if survival is not None:
        d = d.merge(survival, on="veh", how="left")
    else:
        for c in ["Median Days to Breakdown (survival model)", "P(breakdown ≤ 30d)", "P(breakdown ≤ 90d)"]:
            d[c] = pd.NA

    out = d[["rank", "veh", "band", "stress_index", "why", "real_faults_logged",
            "critical_faults_logged", "days_since_last_fault", "systems_affected",
            "worst_fault", "breakdowns_logged", "days_since_last_breakdown",
            "total_downtime_hours", "P(breakdown ≤ 30d)", "P(breakdown ≤ 90d)",
            "Median Days to Breakdown (survival model)", "Urgency", "Recommended Action"]].copy()
    out.columns = ["Rank", "Vehicle", "Risk Band", "Risk Score", "Why Flagged (telemetry)",
                  "Real Faults Logged (2.5mo)", "Critical Faults Logged",
                  "Days Since Last Real Fault", "Systems Affected",
                  "Most Common Real Fault", "Real Breakdowns Logged (5mo)",
                  "Days Since Last Real Breakdown", "Total Downtime Logged (hrs)",
                  "P(breakdown ≤ 30d)", "P(breakdown ≤ 90d)",
                  "Median Days to Breakdown (survival model)", "Urgency", "Recommended Action"]
    return out.sort_values("Rank")


# --------------------------------------------------------------------------- #
# 3. UPCOMING FAULT RISK -- forward forecast, telemetry -> specific future faults
# --------------------------------------------------------------------------- #
# From dtc_forecast.py: telemetry from 2026-02-05 -> 05-29 (before any DTC data
# exists) predicting whether each fault family occurs at all in the full DTC
# window, 2026-05-30 -> 08-11. Numbers below are what was actually measured --
# see dtc_forecast.py's own output for the full baseline-vs-model comparison.
# Only targets that measurably beat chance are shown; any_vcu_fault (CAN bus)
# did not (AUC ~0.42-0.51) and is left out -- CAN/wiring faults look closer to
# random mechanical failure than a slow, telemetry-visible degradation process.
FORECAST_TARGETS = {
    # column suffix in 11_dtc_forecast_by_fault_type.csv : (display name, validated AUC, playbook code to borrow precaution text from)
    "charging_current_alarm": ("Charging Current Alarm", 0.748, "93.98"),
    "any_critical_fault": ("Any Critical-severity fault", 0.691, None),
    "any_bms_fault": ("Any BMS fault", 0.652, None),
    "cell_balance_alarm": ("Cell Balance Alarm", 0.683, "71.87"),
}
FORECAST_PATH = paths.OUTPUTS / "11_dtc_forecast_by_fault_type.csv"
# Per-fault-family time-to-event model (dtc_survival.py) -- gives an actual
# calendar date range for the same four fault families FORECAST_TARGETS
# already validates as binary-forecastable, instead of just a probability.
# any_vcu_fault is absent from both by the same honest finding (not
# forecastable -- see dtc_survival.py's own console output).
SURVIVAL_DTC_PATH = paths.OUTPUTS / "19_dtc_survival_by_fault_type.csv"


def load_dtc_survival() -> pd.DataFrame | None:
    if not SURVIVAL_DTC_PATH.exists():
        print(f"  [skip] {SURVIVAL_DTC_PATH.name} not found -- run dtc_survival.py first "
             f"(date ranges will be omitted from Upcoming Fault Risk)")
        return None
    return pd.read_csv(SURVIVAL_DTC_PATH).set_index("veh")


def build_forecast(playbook: pd.DataFrame, dtc_survival: pd.DataFrame | None = None) -> pd.DataFrame | None:
    if not FORECAST_PATH.exists():
        print(f"  [skip] {FORECAST_PATH.name} not found -- run dtc_forecast.py first")
        return None
    f = pd.read_csv(FORECAST_PATH, index_col=0)
    f.index.name = "veh"
    f = f.reset_index()

    cols = {}
    for suffix, (label, auc, _) in FORECAST_TARGETS.items():
        col = f"risk_{suffix}"
        if col in f.columns:
            cols[col] = f"Risk: {label} (validated AUC {auc})"
    f = f.rename(columns=cols)

    risk_cols = list(cols.values())
    # rank by the two best-validated, best-lead-time targets
    key_cols = [c for c in risk_cols if "Charging Current" in c or "Critical-severity" in c]
    f["_rank_key"] = f[key_cols].mean(axis=1) if key_cols else f[risk_cols].mean(axis=1)

    def expected_date_range(veh: str, suffix: str) -> str:
        if dtc_survival is None or veh not in dtc_survival.index:
            return "(run dtc_survival.py for a date estimate)"
        sv = dtc_survival.loc[veh]
        p30_c, start_c, end_c, oor_c = (f"{suffix}__p_within_30d", f"{suffix}__expected_window_start",
                                        f"{suffix}__expected_window_end", f"{suffix}__beyond_training_range")
        if p30_c not in sv.index or pd.isna(sv.get(p30_c)):
            return "(no validated time-to-event model for this fault)"
        p30 = sv[p30_c]
        oor_note = " -- extrapolated, treat cautiously" if sv.get(oor_c) else ""
        if pd.notna(sv.get(start_c)) and pd.notna(sv.get(end_c)):
            return f"{sv[start_c]} to {sv[end_c]} ({p30*100:.0f}% within 30d){oor_note}"
        return f"window not yet reached in observed data ({p30*100:.0f}% within 30d){oor_note}"

    def top_prediction(row: pd.Series) -> tuple[str, str, str]:
        best_suffix, best_val = None, -1
        for suffix, (label, auc, code) in FORECAST_TARGETS.items():
            col = f"Risk: {label} (validated AUC {auc})"
            if col in row and row[col] > best_val:
                best_val, best_suffix = row[col], suffix
        if best_suffix is None:
            return "(no forecast available)", "", ""
        label, auc, code = FORECAST_TARGETS[best_suffix]
        precaution = ""
        if code:
            match = playbook[playbook["DTC Code"] == code]
            if len(match):
                precaution = match.iloc[0]["Recommended Precaution / Action"]
        if not precaution:
            precaution = ("Elevated risk of a BMS-system fault based on prior SOC-imbalance "
                          "and thermal behaviour. Schedule a BMS/cell-balance diagnostic.")
        date_range = expected_date_range(row["veh"], best_suffix)
        return f"{label} ({best_val*100:.0f}% likelihood, model AUC {auc})", precaution, date_range

    preds = f.apply(top_prediction, axis=1)
    f["Most Likely Upcoming Fault"] = [p[0] for p in preds]
    f["Suggested Pre-emptive Action"] = [p[1] for p in preds]
    f["Expected Date Range"] = [p[2] for p in preds]

    for c in risk_cols:
        f[c] = (f[c] * 100).round(1)

    f = f.sort_values("_rank_key", ascending=False).drop(columns=["_rank_key"])
    out_cols = ["veh"] + risk_cols + ["Most Likely Upcoming Fault", "Expected Date Range",
                                      "Suggested Pre-emptive Action"]
    f = f[out_cols].rename(columns={"veh": "Vehicle"})
    f.insert(0, "Rank", range(1, len(f) + 1))
    return f


# --------------------------------------------------------------------------- #
# 4. FAULT HISTORY -- the raw, dated evidence: what has actually gone wrong
# --------------------------------------------------------------------------- #

def build_history(dtc: pd.DataFrame) -> pd.DataFrame:
    h = dtc[["vehicle_number", "first_occurrence", "last_occurrence", "dtc_code",
            "description", "system", "subsystem", "severity", "symptoms", "causes"]].copy()
    h["dtc_code"] = h["dtc_code"].astype(str)   # match the string form used in Fault Playbook
    # Excel has no timezone-aware datetime type -- strip tz (values are all IST,
    # +05:30, so nothing is lost, just the explicit offset marker).
    h["first_occurrence"] = h["first_occurrence"].dt.tz_localize(None)
    h["last_occurrence"] = h["last_occurrence"].dt.tz_localize(None)
    h["symptoms"] = h["symptoms"].astype(str).str.strip("[]").str.replace("'", "", regex=False)
    h["causes"] = h["causes"].astype(str).str.strip("[]").str.replace("'", "", regex=False)
    h.columns = ["Vehicle", "First Seen", "Last Seen", "DTC Code", "Fault", "System",
                "Subsystem", "Severity", "Symptom", "ECU-Stated Cause"]
    sev_order = {"Critical": 0, "High": 1, "Medium": 2}
    return h.sort_values(["Vehicle", "Severity", "First Seen"],
                         key=lambda s: s.map(sev_order) if s.name == "Severity" else s)


# --------------------------------------------------------------------------- #
# 5. BREAKDOWN HISTORY -- the real, dated depot log (breakdown_ingest.py)
# --------------------------------------------------------------------------- #

def build_breakdown_history(bd_path=BREAKDOWN_PATH) -> pd.DataFrame | None:
    if not bd_path.exists():
        return None
    bd = pd.read_csv(bd_path, parse_dates=["date"])
    h = bd[["vehicle", "date", "depot", "fault_category", "driver_complaint",
           "action_taken", "downtime_hours", "status"]].copy()
    h["downtime_hours"] = h["downtime_hours"].round(2)
    h.columns = ["Vehicle", "Date", "Depot", "Fault Category", "Driver Complaint",
                "Action Taken", "Downtime (hrs)", "Status"]
    return h.sort_values(["Vehicle", "Date"])


# --------------------------------------------------------------------------- #
# styling + writer
# --------------------------------------------------------------------------- #

def _style(ws, df: pd.DataFrame, color_col: str | None = None,
          fill_map: dict | None = None, wrap_cols: list[str] | None = None) -> None:
    for c in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"

    wrap_cols = wrap_cols or []
    for i, col in enumerate(df.columns, start=1):
        if col in wrap_cols:
            ws.column_dimensions[get_column_letter(i)].width = 55
        else:
            sample = df[col].astype(str).head(300)
            width = max(len(str(col)), sample.str.len().quantile(0.85) if len(sample) else 10)
            ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 9), 45)

    for r in range(2, len(df) + 2):
        for c in wrap_cols:
            if c in df.columns:
                ws.cell(row=r, column=list(df.columns).index(c) + 1).alignment = BODY_WRAP

    if color_col and fill_map and color_col in df.columns:
        col_idx = list(df.columns).index(color_col) + 1
        for r, val in enumerate(df[color_col], start=2):
            fill = fill_map.get(str(val))
            if fill:
                ws.cell(row=r, column=col_idx).fill = fill

    if len(df):
        ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
        safe = "T_" + "".join(ch if ch.isalnum() else "_" for ch in ws.title)[:25]
        tbl = Table(displayName=safe, ref=ref)
        tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tbl)


def build_readme(wb) -> None:
    ws = wb.create_sheet("Read Me", 0)
    ws["A1"] = "Fleet Risk & Maintenance Report — Nagpur EKA Fleet"
    ws["A1"].font = TITLE_FONT
    lines = [
        "", "HOW TO USE THIS FILE", "",
        "1. VEHICLE WATCHLIST — start here. Ranked highest-risk first. Each row has a "
        "specific recommended action, not just a risk score. 'Urgency' tells you how "
        "fast: ACT NOW (safety-relevant, e.g. contactor/precharge/charging faults), "
        "Inspect this week, or Routine check. A real breakdown logged at the depot "
        "within the last 14 days always bumps Urgency to at least 'Inspect this "
        "week' and is called out at the front of Recommended Action -- a real "
        "breakdown is ground truth and outranks a telemetry inference.",
        "", "1B. REAL BREAKDOWN + SURVIVAL COLUMNS (Watchlist, right-hand side) -- "
        "sourced from 5 months of depot breakdown logs (251 incidents, 144 "
        "vehicles, Mar-Jul 2026), not telemetry. 'Real Breakdowns Logged' and "
        "'Days Since Last Real Breakdown' are plain counts from that log. The "
        "three 'P(breakdown...)' / 'Median Days to Breakdown' columns come from a "
        "genuine survival (time-to-event) model -- but it is only populated for "
        "92 of 247 vehicles (those with 30+ days of telemetry before the "
        "observation window began) and it was trained and validated ONLY against "
        "HV/Battery, AC/Cooling and Electrical/ITMS breakdowns -- concordance "
        "0.646 (Random Survival Forest), the first result in this project to "
        "clearly beat chance. Two other event definitions were tested and did "
        "NOT beat chance: 'any breakdown including tyre/accident/steering' "
        "(0.534) and 'HV/Battery only' (too few events, 9, to validate). Treat a "
        "blank in these columns as 'not enough data', never as 'low risk'. Full "
        "detail in README.md S:10B.",
        "", "2. UPCOMING FAULT RISK — FORWARD-LOOKING. Telemetry from Feb-May 2026 "
        "forecasting which specific fault each vehicle is heading toward, months "
        "ahead of it happening. Only fault types that were actually validated to be "
        "predictable are shown, with the measured accuracy (AUC) stated next to each "
        "-- e.g. Charging Current Alarm is forecastable months in advance from SOC "
        "imbalance alone (AUC 0.75, the strongest result in this project). CAN-bus "
        "wiring faults are deliberately NOT included here -- they were tested and "
        "found not to be predictable from telemetry, likely because they're closer "
        "to random mechanical damage than a slow-building condition.",
        "", "2B. EXPECTED DATE RANGE (Upcoming Fault Risk) -- a genuine time-to-event "
        "estimate (dtc_survival.py), not just a probability: an actual calendar window "
        "for when the vehicle's most-likely upcoming fault is expected, plus the "
        "probability it lands within 30 days. Built from real DTC first-occurrence "
        "timestamps, cross-validated the same way as every other model in this "
        "report. Two honest limits: (1) the DTC history this is trained on only "
        "spans ~2.5 months, so dates should be read as directional, not precise, "
        "until more months accumulate; (2) a row marked 'extrapolated' means the "
        "vehicle's current telemetry is more extreme than anything the model was "
        "trained on -- its ranking is still meaningful, its exact date less so.",
        "", "3. FAULT PLAYBOOK — what CAN go wrong, in general. Every known fault type "
        "on this fleet: what it means, why it happens, and the precaution to take. "
        "Sourced from the vehicle's own fault codes plus this fleet's own documented "
        "repair history where available.",
        "", "4. FAULT HISTORY — what HAS gone wrong (onboard diagnostics). The real, "
        "dated fault-code record underneath the Watchlist and Playbook: 2,553 faults, "
        "249 vehicles, raised by each vehicle's own onboard diagnostics from "
        "2026-05-30 to 08-11 — independent of maintenance paperwork, this is what the "
        "vehicles themselves reported.",
        "", "5. BREAKDOWN HISTORY — what HAS gone wrong (depot logs). The real, dated "
        "physical breakdown record: 251 incidents, 144 vehicles, logged by hand at "
        "the Khapri and Wathoda depots from 2026-03-02 to 07-31. This is the actual "
        "downtime/repair record, distinct from the vehicle's own onboard diagnostics "
        "in Fault History -- a breakdown here does not always have a matching DTC "
        "and vice versa (mechanical faults like tyre punctures or steering jams have "
        "no telemetry signature at all).",
        "", "WHAT THIS DOES AND DOES NOT TELL YOU", "",
        "Risk Score ranks which vehicles are accumulating the most degradation stress "
        "and real fault activity. For most vehicles it does NOT predict a failure "
        "date -- treat 'ACT NOW' as this week's inspection priority, not 'will fail "
        "on X date'. The exception is the 92 vehicles with a populated survival-model "
        "column (see 1B above): those DO carry a genuine, cross-validated "
        "probability-of-breakdown-by-date, the one place in this report where a real "
        "prognostic estimate exists rather than a risk ranking.",
        "", "A vehicle with zero 'Real Faults Logged' is not necessarily healthy — DTC "
        "history only goes back to 2026-05-30. It means no fault has been recorded in "
        "that window, not that none exists.",
    ]
    r = 2
    for line in lines:
        cell = ws.cell(row=r, column=1, value=line)
        if line and not line.isupper():
            cell.alignment = BODY_WRAP
        elif line.isupper():
            cell.font = SECTION_FONT
        r += 1
    ws.column_dimensions["A"].width = 110


def main() -> None:
    stress = pd.read_csv(paths.OUTPUTS / "07_alarm_index.csv")
    dtc = pd.read_csv(paths.DATA_PROCESSED / "dtc_summary.csv")
    # plain parse_dates=[...] silently leaves these as strings -- the source has
    # mixed sub-second precision ("...13:00:13+05:30" vs "...13.146000+05:30"),
    # which trips pandas' fast fixed-format path. format="ISO8601" handles both.
    for c in ("first_occurrence", "last_occurrence"):
        dtc[c] = pd.to_datetime(dtc[c], format="ISO8601")
    tickets = pd.read_csv(paths.DATA_RAW / "BatteryInterventionLog-2026-08-05.csv")

    breakdowns = load_breakdown_summary()
    survival = load_survival_scores()
    dtc_survival = load_dtc_survival()

    playbook = build_playbook(dtc, tickets)
    watchlist = build_watchlist(stress, dtc, playbook, breakdowns, survival)
    forecast = build_forecast(playbook, dtc_survival)
    history = build_history(dtc)
    breakdown_history = build_breakdown_history()

    print(f"writing {OUT_PATH}")
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        watchlist.to_excel(writer, sheet_name="Vehicle Watchlist", index=False)
        _style(writer.sheets["Vehicle Watchlist"], watchlist, "Risk Band", BAND_FILL,
              wrap_cols=["Why Flagged (telemetry)", "Recommended Action"])

        if forecast is not None:
            forecast.to_excel(writer, sheet_name="Upcoming Fault Risk", index=False)
            _style(writer.sheets["Upcoming Fault Risk"], forecast,
                  wrap_cols=["Most Likely Upcoming Fault", "Expected Date Range",
                            "Suggested Pre-emptive Action"])

        playbook.to_excel(writer, sheet_name="Fault Playbook", index=False)
        _style(writer.sheets["Fault Playbook"], playbook, "Urgency", URGENCY_FILL,
              wrap_cols=["Symptom", "ECU-Stated Cause", "Recommended Precaution / Action"])

        history.to_excel(writer, sheet_name="Fault History", index=False)
        _style(writer.sheets["Fault History"], history, "Severity", SEVERITY_FILL,
              wrap_cols=["Symptom", "ECU-Stated Cause"])

        if breakdown_history is not None:
            breakdown_history.to_excel(writer, sheet_name="Breakdown History", index=False)
            _style(writer.sheets["Breakdown History"], breakdown_history,
                  wrap_cols=["Driver Complaint", "Action Taken"])

        build_readme(writer.book)
        order = {"Read Me": 0, "Vehicle Watchlist": 1, "Upcoming Fault Risk": 2,
                "Fault Playbook": 3, "Fault History": 4, "Breakdown History": 5}
        writer.book._sheets.sort(key=lambda ws: order.get(ws.title, 99))

    print(f"wrote {OUT_PATH}")
    print(f"  Vehicle Watchlist  : {len(watchlist)} vehicles")
    print(f"  Upcoming Fault Risk: {len(forecast) if forecast is not None else 0} vehicles")
    print(f"  Fault Playbook     : {len(playbook)} fault types")
    print(f"  Fault History      : {len(history)} real fault records")
    print(f"  Breakdown History  : {len(breakdown_history) if breakdown_history is not None else 0} real breakdown records")
    print(f"  Watchlist urgency  : {watchlist.Urgency.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
