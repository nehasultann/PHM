"""
Compile every result table in outputs/ (plus a DTC fault summary and an
overview) into one formatted Excel workbook.

Run this any time the underlying CSVs change (e.g. after re-running
alarm_index.py or dtc_validate.py) to refresh the handoff file.

    python export_excel.py
"""

from __future__ import annotations

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

import paths

OUT_PATH = paths.OUTPUTS / "08_PHM_Results.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(color="FFFFFF", bold=True)
TITLE_FONT = Font(bold=True, size=14)
SUBTITLE_FONT = Font(italic=True, size=10, color="595959")
SECTION_FONT = Font(bold=True, size=12, color="1F4E78")

BAND_FILL = {
    "critical": PatternFill("solid", fgColor="F8CBAD"),
    "serious": PatternFill("solid", fgColor="FCE4D6"),
    "watch": PatternFill("solid", fgColor="FFF2CC"),
    "ok": PatternFill("solid", fgColor="E2EFDA"),
}
SEVERITY_FILL = {
    "Critical": PatternFill("solid", fgColor="F8CBAD"),
    "High": PatternFill("solid", fgColor="FFF2CC"),
    "Medium": PatternFill("solid", fgColor="E2EFDA"),
}


def _style_sheet(ws, df: pd.DataFrame, band_col: str | None = None,
                 severity_col: str | None = None, freeze: str = "A2") -> None:
    """Header styling, autofit-ish column widths, a real Excel Table, frozen
    header row, and optional colour-coding on a band/severity column."""
    for c in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for i, col in enumerate(df.columns, start=1):
        sample = df[col].astype(str).head(200)
        width = max(len(str(col)), sample.str.len().quantile(0.9) if len(sample) else 10)
        ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 10), 60)

    ws.freeze_panes = freeze
    ws.row_dimensions[1].height = 30

    if len(df) and len(df.columns):
        ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
        safe_name = "T_" + "".join(c if c.isalnum() else "_" for c in ws.title)[:25]
        tbl = Table(displayName=safe_name, ref=ref)
        tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tbl)

    for target_col, fill_map in ((band_col, BAND_FILL), (severity_col, SEVERITY_FILL)):
        if target_col is None or target_col not in df.columns:
            continue
        col_idx = list(df.columns).index(target_col) + 1
        for r, val in enumerate(df[target_col], start=2):
            fill = fill_map.get(str(val))
            if fill:
                ws.cell(row=r, column=col_idx).fill = fill


def _write_df(writer: pd.ExcelWriter, df: pd.DataFrame, sheet: str, **style_kw) -> None:
    df.to_excel(writer, sheet_name=sheet, index=False)
    _style_sheet(writer.sheets[sheet], df, **style_kw)


def _read(name: str, index_col=None) -> pd.DataFrame | None:
    p = paths.OUTPUTS / name
    if not p.exists():
        print(f"  [skip] {name} not found")
        return None
    return pd.read_csv(p, index_col=index_col)


def build_overview(writer: pd.ExcelWriter, sheets_present: list[tuple[str, str]]) -> None:
    ws = writer.book.create_sheet("Overview", 0)

    ws["A1"] = "Battery PHM — Nagpur EKA Fleet — Results Workbook"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Compiled by export_excel.py from outputs/*.csv — regenerate after any model re-run."
    ws["A2"].font = SUBTITLE_FONT

    row = 4
    ws.cell(row=row, column=1, value="END GOAL").font = SECTION_FONT
    row += 1
    ws.cell(row=row, column=1,
           value="Predict which vehicles are at risk of an upcoming breakdown or fault, "
                 "early enough that maintenance can act before it happens.")
    row += 2

    ws.cell(row=row, column=1, value="KEY FINDINGS").font = SECTION_FONT
    row += 1
    findings = [
        "Real fault ground truth (DTCs) was ingested this session: 2,553 real faults, "
        "249 vehicles, 2.5 months (2026-05-30 to 08-11), raised by each vehicle's own "
        "ECU — independent of our telemetry and of the maintenance-ticket process.",
        "",
        "The shipped Chronic Thermal Stress Index was validated against these real "
        "faults for the first time (non-circular check): Spearman 0.38 "
        "(p=5.1e-10) against severity-weighted real fault burden after recalibration.",
        "",
        "Component weights were recalibrated against real DTC data (NNLS regression, "
        "n=245, R^2=0.259, stable across 5-fold CV). SOC imbalance — previously the "
        "lowest-weighted component — is now the strongest real-fault predictor by a "
        "wide margin; cooling's weight fell to ~0 because its signal is redundant "
        "with thermal + SOC imbalance once both are in the model (it is still "
        "reported in the 'why' column for diagnosis, just not for ranking).",
        "",
        "For the first time in this project, a learned model (LightGBM) clearly beat "
        "a physics baseline: predicting Jun-Aug real DTC fault burden from Feb-May "
        "telemetry (non-overlapping windows, no leakage path), Spearman 0.28 "
        "(p=1.8e-5) vs. physics 0.10 (not significant).",
        "",
        "Motor overheat (DTC 90.91) touches 98% of the fleet (244/249 vehicles) — "
        "a fault family invisible to every prior analysis, which focused only on "
        "the battery pack. Worth investigating on its own.",
        "",
        "No run-to-failure data exists anywhere in this project (median maintenance "
        "downtime is 1 hour). A predicted FAILURE DATE would be fabricated. What is "
        "deliverable, and is delivered here, is a validated risk RANKING.",
    ]
    for line in findings:
        ws.cell(row=row, column=1, value=line)
        if line:
            ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        row += 1
    row += 1

    ws.cell(row=row, column=1, value="SHEET INDEX").font = SECTION_FONT
    row += 1
    headers = ["Sheet", "Contents"]
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    row += 1
    for name, desc in sheets_present:
        ws.cell(row=row, column=1, value=name)
        ws.cell(row=row, column=2, value=desc).alignment = Alignment(wrap_text=True)
        row += 1

    ws.column_dimensions["A"].width = 100
    ws.column_dimensions["B"].width = 70
    for r in range(4, row):
        ws.row_dimensions[r].height = 15


def main() -> None:
    print(f"writing {OUT_PATH}")
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        sheets_present: list[tuple[str, str]] = []

        # ---- 1. the shipped deliverable ----
        d = _read("07_alarm_index.csv")
        if d is not None:
            d = d.sort_values("rank") if "rank" in d.columns else d
            _write_df(writer, d, "Stress Index (SHIPPED)", band_col="band")
            sheets_present.append((
                "Stress Index (SHIPPED)",
                "THE DELIVERABLE. Chronic Thermal Stress Index, v2 weights (recalibrated "
                "against real DTC data). 247 vehicles ranked, banded, with plain-language "
                "reasons. Highest stress_index = most degradation exposure accumulated."))

        # ---- 2. DTC validation ----
        d = _read("09_dtc_validation.csv", index_col=0)
        if d is not None:
            d = d.reset_index().rename(columns={d.index.name or "index": "veh"})
            d = d.sort_values("stress_index", ascending=False)
            _write_df(writer, d, "DTC Validation", band_col="band")
            sheets_present.append((
                "DTC Validation",
                "Does the stress index actually predict real ECU-raised faults? Per-vehicle "
                "join of the stress index against real DTC fault counts (n_faults, "
                "weighted_faults, n_critical, n_bms, n_hvac). Spearman 0.38 overall (p=5e-10)."))

        # ---- 3. DTC forward-propensity model ----
        d = _read("10_dtc_propensity_ranking.csv", index_col=0)
        if d is not None:
            d = d.reset_index().rename(columns={d.index.name or "index": "veh"})
            d = d.sort_values("rank") if "rank" in d.columns else d
            _write_df(writer, d, "DTC Propensity Model")
            sheets_present.append((
                "DTC Propensity Model",
                "The first ML win in this project: predicts Jun-Aug real DTC fault burden "
                "from Feb-May telemetry (non-overlapping windows). LightGBM out-of-fold "
                "score per vehicle. Spearman 0.28 (p=1.8e-5) vs. physics baseline 0.10 (n.s.)."))

        # ---- 4. DTC raw fault summary (system/code breakdown) ----
        dtc = None
        dtc_path = paths.DATA_PROCESSED / "dtc_summary.csv"
        if dtc_path.exists():
            dtc = pd.read_csv(dtc_path, parse_dates=["first_occurrence", "last_occurrence"])
            by_code = (dtc.groupby(["dtc_code", "description", "system", "subsystem", "severity"])
                          .agg(rows=("vehicle_number", "size"),
                               vehicles=("vehicle_number", "nunique"))
                          .reset_index().sort_values("rows", ascending=False))
            _write_df(writer, by_code, "DTC Fault Codes", severity_col="severity")
            sheets_present.append((
                "DTC Fault Codes",
                "Every distinct DTC code observed 2026-05-30 to 08-11, with row/vehicle "
                "counts. Top: Motor Overheat (90.91) on 244/249 vehicles (98% of fleet)."))

            by_veh = (dtc.groupby("vehicle_number")
                         .agg(n_faults=("dtc_code", "size"),
                              n_distinct_codes=("dtc_code", "nunique"),
                              n_critical=("severity", lambda s: (s == "Critical").sum()),
                              n_high=("severity", lambda s: (s == "High").sum()),
                              n_medium=("severity", lambda s: (s == "Medium").sum()),
                              n_bms=("system", lambda s: (s == "BMS").sum()),
                              n_hvac=("system", lambda s: (s == "HVAC").sum()),
                              n_mcu=("system", lambda s: (s == "MCU").sum()),
                              n_vcu=("system", lambda s: (s == "VCU").sum()))
                         .reset_index().rename(columns={"vehicle_number": "veh"})
                         .sort_values("n_faults", ascending=False))
            _write_df(writer, by_veh, "DTC By Vehicle")
            sheets_present.append((
                "DTC By Vehicle",
                "Real DTC fault counts per vehicle, by severity and by system. The rawest "
                "form of the new ground truth — 249 vehicles, 2,553 total fault records."))

        # ---- 5. everything else that was tried ----
        others = [
            ("04_vehicle_risk_ranking.csv", "veh", "Vehicle Risk (vs. tickets)", None,
             "Vehicle-level breakdown propensity vs. maintenance tickets (not DTCs). "
             "Physics baseline beat every learned-model attempt here across 4 windows."),
            ("05_alarm_propensity_ranking.csv", "veh", "Alarm Propensity", None,
             "Forward prediction of OUR OWN threshold-rule alarm burden. Persistence "
             "('it alarmed before, so it will again') beat the learned model, 0.61 vs 0.53."),
            ("06_thermal_residual_ranking.csv", "veh", "Thermal Residual", None,
             "Conditional ML attempt: temperature predicted from load/ambient conditions "
             "alone (R^2=0.73); residual = actual minus expected. Marginal over raw dose "
             "because this fleet's conditions are too homogeneous for it to pay off."),
            ("01_phase1_worklist.csv", "veh", "Phase 1 Worklist", "band",
             "Original Phase 1 day-level worklist, before the vehicle-level reframe."),
            ("02_phase1_stale_vehicles.csv", "veh", "Phase 1 Stale Vehicles", None,
             "Vehicles whose telemetry stopped reporting — one for 62 days. "
             "Operational issue, independent of any model."),
            ("03_efficiency_drift.csv", "veh", "Efficiency Drift (CAUTION)", None,
             "kWh/km drift per vehicle. CAUTION: this is SEASONAL (AC load falling as "
             "Nagpur cools into monsoon), not battery degradation. Kept for the record; "
             "do not use as a health signal without ambient normalisation."),
        ]
        for fname, idxcol, sheet, band, desc in others:
            d = _read(fname, index_col=0 if idxcol else None)
            if d is None:
                continue
            if idxcol:
                # Name the index BEFORE reset_index(), not after -- renaming
                # post-reset risks touching the wrong column when the source
                # CSV's first column had a blank header (index.name is None,
                # so pandas would otherwise create a generic "index" column).
                d.index.name = idxcol
                d = d.reset_index()
            _write_df(writer, d, sheet, band_col=band)
            sheets_present.append((sheet, desc))

        build_overview(writer, sheets_present)

        # reorder: Overview first (already inserted at index 0), rest as written
        writer.book._sheets.sort(key=lambda ws: 0 if ws.title == "Overview" else 1)

    print(f"wrote {OUT_PATH}  ({len(sheets_present)} data sheets + overview)")


if __name__ == "__main__":
    main()
