"""
Standalone Excel export for the two forward-looking capabilities in this
project, side by side, instead of buried on separate sheets inside the much
bigger 15_Fleet_Risk_Report.xlsx:

  WHICH fault  -- dtc_forecast.py's validated per-fault-type risk (AUC 0.65-0.75)
  WHAT WINDOW  -- survival_model.py's validated time-to-breakdown (concordance 0.646)

These are two SEPARATE models with different event definitions (specific
fault type vs. a merged HV/Battery+AC/Cooling+Electrical/ITMS bucket) -- shown
together here for convenience, not because they've been fused into one
calibrated "fault X within window Y" joint estimate. See the Read Me sheet
and README.md S:9B/S:10B for why that fusion doesn't exist yet (event counts
too small once split further).

Reuses export_fleet_report.py's playbook/forecast/survival builders directly
rather than reimplementing them.

    python export_upcoming_forecast.py
"""

from __future__ import annotations

import pandas as pd

import paths
import export_fleet_report as efr

OUT_PATH = paths.OUTPUTS / "18_Upcoming_Fault_Forecast.xlsx"


def build_combined(forecast: pd.DataFrame, survival: pd.DataFrame | None) -> pd.DataFrame:
    risk_cols = [c for c in forecast.columns if c.startswith("Risk:")]
    merged = forecast.copy()
    window_cols: list[str] = []
    if survival is not None:
        sv = survival.rename(columns={"veh": "Vehicle"})
        merged = merged.merge(sv, on="Vehicle", how="left")
        window_cols = [c for c in
                       ["P(breakdown ≤ 30d)", "P(breakdown ≤ 90d)",
                        "Median Days to Breakdown (survival model)"]
                       if c in merged.columns]

    final_cols = (["Rank", "Vehicle"] + risk_cols + ["Most Likely Upcoming Fault"]
                 + window_cols + ["Suggested Pre-emptive Action"])
    return merged[[c for c in final_cols if c in merged.columns]]


def build_readme(wb, n_which: int, n_when: int) -> None:
    ws = wb.create_sheet("Read Me", 0)
    ws["A1"] = "Upcoming Fault Forecast — Which Fault, What Window"
    ws["A1"].font = efr.TITLE_FONT
    lines = [
        "", "WHAT THIS IS", "",
        f"Two validated forward-looking models, side by side. WHICH: {n_which} "
        "vehicles have a per-fault-type risk score for 4 specific fault types "
        "that were tested and shown to be forecastable months ahead from "
        "telemetry alone (dtc_forecast.py). WHEN: "
        f"{n_when} of those vehicles additionally have a genuine survival-model "
        "time window -- median days to breakdown, and probability within 30/90 "
        "days (survival_model.py).",
        "", "THESE ARE TWO SEPARATE MODELS, NOT ONE JOINT ANSWER", "",
        "The WHICH columns are validated per specific fault type (Charging "
        "Current Alarm, Any Critical fault, Any BMS fault, Cell Balance Alarm). "
        "The WHEN columns are validated only for a MERGED bucket of breakdown "
        "categories (HV/Battery + AC/Cooling + Electrical/ITMS combined) -- "
        "splitting the survival model further, to Charging Current Alarm alone "
        "for example, was tested and found underpowered (README S:9B/S:10B: "
        "each category has too few real breakdown events, 5-14, to trust). "
        "Read a row as \"this vehicle is at elevated risk of fault type X, and "
        "separately, elevated risk of a telemetry-relevant breakdown generally "
        "within window Y\" -- not as \"fault X will happen within window Y\", "
        "which has not been validated as a single claim.",
        "", "COVERAGE", "",
        f"WHICH columns: populated for all {n_which} vehicles with enough "
        "telemetry in the Feb-May 2026 feature window. WHEN columns: populated "
        f"for only {n_when} of those -- the rest are BLANK because they lack 30 "
        "days of telemetry before the survival model's 2026-03-01 origin date, "
        "not because they are low risk. Never read a blank WHEN cell as "
        "reassuring.",
        "", "SHEETS", "",
        "1. COMBINED -- one row per vehicle, both models' outputs together.",
        "2. UPCOMING FAULT RISK (WHICH) -- the full per-fault-type breakdown, "
        "same data as 15_Fleet_Risk_Report.xlsx's sheet of the same name.",
        "3. SURVIVAL WINDOW (WHEN) -- the full time-to-breakdown detail, same "
        "data as the relevant columns in 15_Fleet_Risk_Report.xlsx's Vehicle "
        "Watchlist.",
    ]
    r = 2
    for line in lines:
        cell = ws.cell(row=r, column=1, value=line)
        if line and not line.isupper():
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

    playbook = efr.build_playbook(dtc, tickets)
    forecast = efr.build_forecast(playbook)
    if forecast is None:
        print("No forecast available -- run dtc_forecast.py first.")
        return
    survival = efr.load_survival_scores()

    combined = build_combined(forecast, survival)
    n_when = int(combined["P(breakdown ≤ 30d)"].notna().sum()) if survival is not None else 0

    print(f"writing {OUT_PATH}")
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="Combined", index=False)
        efr._style(writer.sheets["Combined"], combined,
                  wrap_cols=["Most Likely Upcoming Fault", "Suggested Pre-emptive Action"])

        forecast.to_excel(writer, sheet_name="Upcoming Fault Risk (WHICH)", index=False)
        efr._style(writer.sheets["Upcoming Fault Risk (WHICH)"], forecast,
                  wrap_cols=["Most Likely Upcoming Fault", "Suggested Pre-emptive Action"])

        if survival is not None:
            sv_out = survival.rename(columns={"veh": "Vehicle"}).sort_values(
                "P(breakdown ≤ 30d)", ascending=False)
            sv_out.to_excel(writer, sheet_name="Survival Window (WHEN)", index=False)
            efr._style(writer.sheets["Survival Window (WHEN)"], sv_out)

        build_readme(writer.book, len(forecast), n_when)
        order = {"Read Me": 0, "Combined": 1, "Upcoming Fault Risk (WHICH)": 2, "Survival Window (WHEN)": 3}
        writer.book._sheets.sort(key=lambda ws: order.get(ws.title, 99))

    print(f"wrote {OUT_PATH}")
    print(f"  Combined       : {len(combined)} vehicles ({n_when} with a survival window)")


if __name__ == "__main__":
    main()
