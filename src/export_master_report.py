"""
One workbook, everything -- merges the four separate Excel deliverables
(15_Fleet_Risk_Report, 08_PHM_Results, 17_Correlation_Matrix_Report,
18_Upcoming_Fault_Forecast) plus the new per-fault-family date-range detail
(dtc_survival.py) into a single file, instead of four.

Deliberately does NOT reimplement any builder logic -- every sheet here is
produced by calling the same function the standalone report already uses
(export_fleet_report.py, correlation_matrix.py, export_upcoming_forecast.py,
export_excel.py), so this can never drift out of sync with what those scripts
individually verify. Re-run whenever any of them would need re-running.

    python export_master_report.py
"""

from __future__ import annotations

import pandas as pd

import paths
import export_fleet_report as efr
import export_upcoming_forecast as euf
import correlation_matrix as cm

OUT_PATH = paths.OUTPUTS / "20_PHM_Master_Report.xlsx"


def _read_csv(name: str, index_col=None) -> pd.DataFrame | None:
    p = paths.OUTPUTS / name
    if not p.exists():
        print(f"  [skip] {name} not found")
        return None
    return pd.read_csv(p, index_col=index_col)


def _write(writer, df: pd.DataFrame, sheet: str, **style_kw) -> None:
    df.to_excel(writer, sheet_name=sheet, index=False)
    efr._style(writer.sheets[sheet], df, **style_kw)


def build_readme(wb, counts: dict[str, int]) -> None:
    ws = wb.create_sheet("Read Me", 0)
    ws["A1"] = "PHM Master Report — Nagpur EKA Fleet — Everything, One Workbook"
    ws["A1"].font = efr.TITLE_FONT
    lines = [
        "", "WHAT THIS IS", "",
        "Every result this project has produced, merged from four previously "
        "separate files into one: the action sheet (Fleet Risk Report), the "
        "full technical record (every model tried, including negative "
        "results), the telemetry <-> fault correlation grid, and the forward-"
        "looking which-fault/what-window forecasts -- now including genuine "
        "calendar date ranges per fault family (dtc_survival.py), not just a "
        "probability. Regenerate with `python export_master_report.py` any "
        "time an upstream script re-runs; nothing here is computed "
        "independently of the standalone scripts, only assembled from them.",
        "", "HOW TO READ THIS WORKBOOK, IN ORDER", "",
        "1-2. VEHICLE WATCHLIST / UPCOMING FAULT RISK -- start here. Who to "
        "inspect this week, and which specific fault each vehicle is heading "
        "toward, with an expected date range where validated.",
        "3. DTC SURVIVAL DETAIL -- the full per-fault-family date-range output "
        "(all 4 forecastable fault types side by side, not just each "
        "vehicle's single most-likely one as shown on sheet 2).",
        "4. SURVIVAL WINDOW (BREAKDOWN) -- the separate, real-breakdown-log-"
        "based time-to-event model (92 vehicles, concordance 0.646).",
        "5. COMBINED (WHICH + WHEN) -- both forward-looking models side by "
        "side for convenience. They are NOT one fused joint estimate -- see "
        "that sheet's own caveat before reading a row as a single claim.",
        "6-8. FAULT PLAYBOOK / FAULT HISTORY / BREAKDOWN HISTORY -- what CAN "
        "go wrong (playbook) vs. what HAS gone wrong, from two independent "
        "real records (ECU fault codes, and depot repair logs).",
        "9-11. CORRELATION GRID / SIGNIFICANT FINDINGS / FULL GRID -- every "
        "telemetry parameter vs. every established target, FDR-corrected. "
        "The audit trail for *why* any model above flags what it flags.",
        "12+. TECHNICAL RECORD -- every model this project tried, including "
        "the ones that did NOT beat a simple baseline. Kept on the record "
        "deliberately so nothing gets re-tried without reason -- see each "
        "sheet's description below.",
        "", "ON TRUSTING DATES VS. RANKINGS", "",
        "Every ranking in this workbook (Watchlist risk score, Upcoming Fault "
        "Risk percentages, DTC Survival Detail probabilities) is cross-"
        "validated and safe to act on for PRIORITISATION -- which vehicle "
        "before which. Actual CALENDAR DATES are newer and weaker: the DTC "
        "history behind DTC Survival Detail only spans ~2.5 months, so most "
        "vehicles show 'window not yet reached' rather than a bounded date, "
        "and any row flagged 'extrapolated' should be read as an elevated-risk "
        "signal, not a literal date. This will sharpen as more months of DTC "
        "data accumulate; it does not need a different model to fix.",
        "", "SHEET INDEX", "",
    ]
    for name, n in counts.items():
        lines.append(f"  {name} -- {n} rows")
    r = 2
    for line in lines:
        cell = ws.cell(row=r, column=1, value=line)
        if line and not line.isupper() and not line.startswith("  "):
            cell.alignment = efr.BODY_WRAP
        elif line.isupper():
            cell.font = efr.SECTION_FONT
        r += 1
    ws.column_dimensions["A"].width = 110


def main() -> None:
    dtc = pd.read_csv(paths.DATA_PROCESSED / "dtc_summary.csv")
    for c in ("first_occurrence", "last_occurrence"):
        dtc[c] = pd.to_datetime(dtc[c], format="ISO8601")
    tickets = pd.read_csv(paths.DATA_RAW / "BatteryInterventionLog-2026-08-05.csv")
    stress = pd.read_csv(paths.OUTPUTS / "07_alarm_index.csv")

    breakdowns = efr.load_breakdown_summary()
    survival = efr.load_survival_scores()
    dtc_survival = efr.load_dtc_survival()

    playbook = efr.build_playbook(dtc, tickets)
    watchlist = efr.build_watchlist(stress, dtc, playbook, breakdowns, survival)
    forecast = efr.build_forecast(playbook, dtc_survival)
    history = efr.build_history(dtc)
    breakdown_history = efr.build_breakdown_history()

    counts: dict[str, int] = {}
    print(f"writing {OUT_PATH}")
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        # ---- 1-2. the action sheet ----
        _write(writer, watchlist, "Vehicle Watchlist", color_col="Risk Band", fill_map=efr.BAND_FILL,
              wrap_cols=["Why Flagged (telemetry)", "Recommended Action"])
        counts["Vehicle Watchlist"] = len(watchlist)

        if forecast is not None:
            _write(writer, forecast, "Upcoming Fault Risk",
                  wrap_cols=["Most Likely Upcoming Fault", "Expected Date Range",
                            "Suggested Pre-emptive Action"])
            counts["Upcoming Fault Risk"] = len(forecast)

        # ---- 3. new: full per-fault-family date-range detail ----
        if dtc_survival is not None:
            dsv = dtc_survival.reset_index().rename(columns={"veh": "Vehicle"})
            _write(writer, dsv, "DTC Survival Detail")
            counts["DTC Survival Detail"] = len(dsv)

        # ---- 4. breakdown-based survival, full detail ----
        if survival is not None:
            sv_out = survival.rename(columns={"veh": "Vehicle"}).sort_values(
                "P(breakdown ≤ 30d)", ascending=False)
            _write(writer, sv_out, "Survival Window (Breakdown)")
            counts["Survival Window (Breakdown)"] = len(sv_out)

        # ---- 5. WHICH + WHEN combined ----
        if forecast is not None:
            combined = euf.build_combined(forecast, survival)
            _write(writer, combined, "Combined (Which + When)",
                  wrap_cols=["Most Likely Upcoming Fault", "Suggested Pre-emptive Action"])
            counts["Combined (Which + When)"] = len(combined)

        # ---- 6-8. playbook / history / breakdown history ----
        _write(writer, playbook, "Fault Playbook", color_col="Urgency", fill_map=efr.URGENCY_FILL,
              wrap_cols=["Symptom", "ECU-Stated Cause", "Recommended Precaution / Action"])
        counts["Fault Playbook"] = len(playbook)

        _write(writer, history, "Fault History", color_col="Severity", fill_map=efr.SEVERITY_FILL,
              wrap_cols=["Symptom", "ECU-Stated Cause"])
        counts["Fault History"] = len(history)

        if breakdown_history is not None:
            _write(writer, breakdown_history, "Breakdown History",
                  wrap_cols=["Driver Complaint", "Action Taken"])
            counts["Breakdown History"] = len(breakdown_history)

        # ---- 9-11. correlation grid (reuses correlation_matrix.py's own builders) ----
        print("  building correlation grid (reused from correlation_matrix.py)...")
        dtc_block = cm.build_dtc_block()
        surv_block = cm.build_survival_block()
        full = pd.concat([dtc_block, surv_block], ignore_index=True).sort_values(["target", "p_fdr"])

        cm.build_grid_sheet(writer.book, full)
        counts["Correlation Grid"] = full.feature.nunique()

        sig_df = cm.build_significant_sheet(full)
        ws_sig = writer.book.create_sheet("Significant Findings")
        for j, col in enumerate(sig_df.columns, start=1):
            ws_sig.cell(row=1, column=j, value=col)
        for i, (_, row) in enumerate(sig_df.iterrows(), start=2):
            for j, val in enumerate(row, start=1):
                ws_sig.cell(row=i, column=j, value=val)
        cm._style_table(ws_sig, sig_df)
        counts["Significant Findings"] = len(sig_df)

        full_out = full[["target", "target_kind", "feature", "rho", "p", "p_fdr", "n", "significant"]].round(4).copy()
        full_out.columns = ["Target", "Target Description", "Parameter", "Correlation (rho)",
                            "P (raw)", "P (FDR-corrected)", "n", "Significant"]
        ws_full = writer.book.create_sheet("Full Correlation Grid (raw)")
        for j, col in enumerate(full_out.columns, start=1):
            ws_full.cell(row=1, column=j, value=col)
        for i, (_, row) in enumerate(full_out.iterrows(), start=2):
            for j, val in enumerate(row, start=1):
                ws_full.cell(row=i, column=j, value=val)
        cm._style_table(ws_full, full_out, wrap_cols=["Target Description"])
        counts["Full Correlation Grid (raw)"] = len(full_out)

        # ---- 12+. technical record: every model tried (same set as export_excel.py) ----
        stress_sorted = stress.sort_values("rank") if "rank" in stress.columns else stress
        _write(writer, stress_sorted, "Stress Index (SHIPPED)", color_col="band", fill_map=efr.BAND_FILL)
        counts["Stress Index (SHIPPED)"] = len(stress_sorted)

        d = _read_csv("09_dtc_validation.csv", index_col=0)
        if d is not None:
            d = d.reset_index().rename(columns={d.index.name or "index": "veh"}).sort_values("stress_index", ascending=False)
            _write(writer, d, "DTC Validation", color_col="band", fill_map=efr.BAND_FILL)
            counts["DTC Validation"] = len(d)

        d = _read_csv("10_dtc_propensity_ranking.csv", index_col=0)
        if d is not None:
            d = d.reset_index().rename(columns={d.index.name or "index": "veh"})
            d = d.sort_values("rank") if "rank" in d.columns else d
            _write(writer, d, "DTC Propensity Model")
            counts["DTC Propensity Model"] = len(d)

        by_code = (dtc.groupby(["dtc_code", "description", "system", "subsystem", "severity"])
                      .agg(rows=("vehicle_number", "size"), vehicles=("vehicle_number", "nunique"))
                      .reset_index().sort_values("rows", ascending=False))
        _write(writer, by_code, "DTC Fault Codes", color_col="severity", fill_map=efr.SEVERITY_FILL)
        counts["DTC Fault Codes"] = len(by_code)

        by_veh = (dtc.groupby("vehicle_number")
                     .agg(n_faults=("dtc_code", "size"), n_distinct_codes=("dtc_code", "nunique"),
                          n_critical=("severity", lambda s: (s == "Critical").sum()),
                          n_high=("severity", lambda s: (s == "High").sum()),
                          n_medium=("severity", lambda s: (s == "Medium").sum()),
                          n_bms=("system", lambda s: (s == "BMS").sum()),
                          n_hvac=("system", lambda s: (s == "HVAC").sum()),
                          n_mcu=("system", lambda s: (s == "MCU").sum()),
                          n_vcu=("system", lambda s: (s == "VCU").sum()))
                     .reset_index().rename(columns={"vehicle_number": "veh"}).sort_values("n_faults", ascending=False))
        _write(writer, by_veh, "DTC By Vehicle")
        counts["DTC By Vehicle"] = len(by_veh)

        others = [
            ("04_vehicle_risk_ranking.csv", "veh", "Vehicle Risk (vs. tickets)", None),
            ("05_alarm_propensity_ranking.csv", "veh", "Alarm Propensity", None),
            ("06_thermal_residual_ranking.csv", "veh", "Thermal Residual", None),
            ("01_phase1_worklist.csv", "veh", "Phase 1 Worklist", "band"),
            ("02_phase1_stale_vehicles.csv", "veh", "Phase 1 Stale Vehicles", None),
            ("03_efficiency_drift.csv", "veh", "Efficiency Drift (CAUTION)", None),
        ]
        for fname, idxcol, sheet, band in others:
            d = _read_csv(fname, index_col=0 if idxcol else None)
            if d is None:
                continue
            if idxcol:
                d.index.name = idxcol
                d = d.reset_index()
            fill_map = efr.BAND_FILL if band else None
            _write(writer, d, sheet, color_col=band, fill_map=fill_map)
            counts[sheet] = len(d)

        build_readme(writer.book, counts)
        order = ["Read Me", "Vehicle Watchlist", "Upcoming Fault Risk", "DTC Survival Detail",
                "Survival Window (Breakdown)", "Combined (Which + When)", "Fault Playbook",
                "Fault History", "Breakdown History", "Correlation Grid", "Significant Findings",
                "Full Correlation Grid (raw)", "Stress Index (SHIPPED)", "DTC Validation", "DTC Propensity Model",
                "DTC Fault Codes", "DTC By Vehicle", "Vehicle Risk (vs. tickets)",
                "Alarm Propensity", "Thermal Residual", "Phase 1 Worklist",
                "Phase 1 Stale Vehicles", "Efficiency Drift (CAUTION)"]
        rank = {name: i for i, name in enumerate(order)}
        writer.book._sheets.sort(key=lambda ws: rank.get(ws.title, 99))

    print(f"wrote {OUT_PATH}  ({len(counts)} data sheets + Read Me)")
    for name, n in counts.items():
        print(f"  {name:32s} {n} rows")


if __name__ == "__main__":
    main()
