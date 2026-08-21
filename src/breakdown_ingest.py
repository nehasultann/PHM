"""
Consolidate the depot breakdown/reconciliation logs into one clean events table.

WHY THIS MATTERS
----------------
Every prognostics attempt in this project so far has worked around the absence
of real breakdown/downtime data -- DTC codes were used as the best available
proxy for "something is actually wrong" because no genuine repair event with a
start time, an end time, and a real outcome existed anywhere in the pipeline.

These files ARE that data. Two source families, both real depot logs:

    data/raw/breakdown_logs/NTSPL Khapri depo breakdown/*.xlsx
        5 files, "Daily Maintenance Report" sheet, Mar-Jul 2026, Khapri depot.
    data/raw/breakdown_logs/NTSPL Wathoda depo breakdown/*.xlsx
        7 files, "12M AC" sheet, Mar-Jul 2026, Wathoda + Lakadganj depots.

Both carry THREE real timestamps per incident (reporting / mechanic-attend /
resolved) plus root cause text, action taken, spare part used, and a KM-loss
figure -- i.e. genuine downtime duration and a real economic-impact number,
neither of which existed in this project before now.

DATA QUALITY FOUND WHILE BUILDING THIS
----------------------------------------
  * Khapri's first ~12 rows in some files have a DATE entry bug: the fill
    pattern incremented the MONTH instead of the DAY (Jan 4, Feb 4, Mar 4...
    in a report titled "April"). Detected by requiring the parsed date's
    month to match the report's declared month; mismatches are dropped and
    counted, not silently kept.
  * "No breakdown" placeholder rows (a day with nothing to report) are real
    and informative -- they mark a vehicle-day where nothing happened. Kept
    as a separate flag, not merged into the incident table, since they are
    not associated with a specific vehicle.
  * April-Wathoda and April-Lakadganj's sheets open with IDENTICAL rows
    (same vehicle, same date, same free-text complaint) -- one file's rows
    were evidently copy-pasted as a starting template for the other and not
    fully replaced. RESOLVED: Wathoda is the larger, more complete file (26
    vs 18 rows) and its rows are kept; the Lakadganj file's rows that exactly
    match (vehicle, date, driver_complaint) are treated as the copy-paste
    artifact and dropped. Genuinely distinct Lakadganj rows are kept.
  * One row carries year 2025 instead of 2026 (file is "June wathoda 2026",
    row reads 2025-06-25) -- a plausible fat-finger, corrected to 2026.
  * `fault_group` is free text with ~40 spellings for ~10 real categories
    (same problem as `alarm_type` in the maintenance ticket log). Normalised
    via CATEGORY_MAP below; anything unmatched falls into "Other/Unclassified"
    rather than being silently dropped or guessed at.

    python breakdown_ingest.py
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import openpyxl

import paths

RAW_DIR = paths.DATA_RAW / "breakdown_logs"
OUT_PATH = paths.DATA_PROCESSED / "breakdown_events.csv"
QC_PATH = paths.OUTPUTS / "12_breakdown_ingest_qc.csv"

MONTH_FROM_FILENAME = {
    "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
}

KHAPRI_COLS = {
    "sr_no": "Sr. No.", "date": "Date", "vehicle": "Vehicle No.", "kms": "KMs",
    "type_of_work": "Type of Work", "route": "Route", "location": "Location",
    "driver_no": "Driver No.", "driver_complaint": "Driver Complaint",
    "group": "Breakdown Parameters", "action_taken": "Action Taken",
    "part_used": "Spare part used", "reporting_time": "Bus Reporting Time depot",
    "attend_time": "Mech. Attend Time", "resolving_time": "Complaint resolving Time",
    "attended_by": "Attended By", "supervisor": "Floor Supervisor",
    "trip_loss": "Trip Loss", "loss_kms": "Loss KMs",
    "status": "Status of Complain", "unit_status": "Unit Status",
}
WATHODA_COLS = {
    "sr_no": "SR NO", "date": "DATE", "vehicle": "VEHICLE NO", "kms": "KMS.",
    "type_of_work": "TYPE OF WORK", "route": "ROUTE", "location": "LOCATION",
    "driver_no": "DRIVER NO.", "driver_complaint": "DRIVER COMPLAINT",
    "group": "GROUP", "action_taken": "ACTION TAKEN", "part_used": "PART USED",
    "reporting_time": "REPORTING TIME", "attend_time": "Mech.  Attend  Time",
    "resolving_time": "COMPLAINT RESOLVING TIME", "attended_by": "ATTEND BY",
    "supervisor": "SUPERVISOR(FLOOR)", "loss_kms": "LOSS.KMS",
    "status": "COMPLAINT STATUS             OPEN /CLOSE", "unit_status": "UNIT STATUS",
}

VEH_RE = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,3}\d{2,4}$")

# Every raw fault_group value seen across all 12 files (checked by hand),
# collapsed to ~10 real categories. Order matters -- first match wins, so
# more specific patterns are listed before generic ones.
CATEGORY_RULES: list[tuple[str, str]] = [
    (r"^hv|motor heat|lv batter", "HV/Battery"),
    (r"^ac\b|^ac |air condition|cooling system|ac defect", "AC/Cooling"),
    (r"^brake", "Brake"),
    (r"steer|suspension|susoension", "Steering/Suspension"),
    (r"^accident|glass broken|orvm damage|body damage|u bolt", "Accident/Body damage"),
    (r"^tyre", "Tyre"),
    (r"air pressure", "Air/Pneumatic"),
    (r"itms|its system|electrical|^horn$|^door$|door system", "Electrical/ITMS"),
    (r"no breakdown", "(no breakdown)"),
]


def normalise_fault_group(raw: str | None) -> str:
    if raw is None or not str(raw).strip():
        return "Other/Unclassified"
    low = str(raw).strip().lower()
    for pattern, label in CATEGORY_RULES:
        if re.search(pattern, low):
            return label
    return "Other/Unclassified"


def _find_header_row(ws, expect_cols: dict) -> int | None:
    """Header isn't always on row 2 -- one file has it on row 4."""
    needle = expect_cols["sr_no"]
    for r in range(1, min(ws.max_row, 10) + 1):
        for c in range(1, min(ws.max_column, 5) + 1):
            if ws.cell(row=r, column=c).value == needle:
                return r
    return None


def _month_from_filename(name: str) -> int | None:
    """Reporting month from the filename, by month NAME or by numeric date.

    The numeric fallback is not cosmetic. Returning None disables the
    date-entry-bug guard in _read_sheet() for that whole file -- silently, with
    the QC table then reporting 0 mismatches dropped, which reads identically to
    "this file was clean". "KHAPRI RECONCILATION 31-5-2026.xlsx" hit exactly
    that: it names its month numerically, so its 9 rows were accepted entirely
    unchecked while the sibling Khapri files that DID parse dropped 11 and 12
    bug-corrupted rows each.
    """
    low = name.lower()
    for k, v in MONTH_FROM_FILENAME.items():
        if k in low:
            return v
    # DD-MM-YY / DD-MM-YYYY (also DD/MM/YY) -- these files are day-first, so
    # the middle field is the month: "31-5-2026" -> May, "31-03-26" -> March.
    m = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b", low)
    if m and 1 <= int(m.group(2)) <= 12:
        return int(m.group(2))
    return None


def _to_hours(t) -> float | None:
    if isinstance(t, time):
        return t.hour + t.minute / 60 + t.second / 3600
    if isinstance(t, datetime):
        return t.hour + t.minute / 60 + t.second / 3600
    return None


def _read_sheet(path: Path, sheet: str, col_map: dict, depot: str, expected_month: int | None):
    wb = openpyxl.load_workbook(path, data_only=True)
    if sheet not in wb.sheetnames:
        return [], {"file": path.name, "issue": f"sheet '{sheet}' missing"}
    ws = wb[sheet]
    hdr_row = _find_header_row(ws, col_map)
    if hdr_row is None:
        return [], {"file": path.name, "issue": "header row not found"}

    headers = {ws.cell(row=hdr_row, column=c).value: c for c in range(1, ws.max_column + 1)}
    colidx = {k: headers.get(v) for k, v in col_map.items()}
    missing = [k for k, v in colidx.items() if v is None]

    rows, no_breakdown, date_bugs = [], 0, 0
    for r in range(hdr_row + 1, ws.max_row + 1):
        def get(key):
            c = colidx.get(key)
            return ws.cell(row=r, column=c).value if c else None

        date_val = get("date")
        veh = get("vehicle")
        if date_val is None and veh is None:
            continue
        if isinstance(veh, str) and "no breakdown" in veh.lower():
            no_breakdown += 1
            continue
        if not isinstance(date_val, datetime):
            continue
        if expected_month is not None and date_val.month != expected_month:
            date_bugs += 1
            continue
        if not isinstance(veh, str) or not veh.strip():
            continue

        rows.append({
            "depot": depot, "source_file": path.name, "date": date_val.date(),
            "vehicle": veh.strip().upper(), "odometer_km": get("kms"),
            "type_of_work": get("type_of_work"), "route": get("route"),
            "location": get("location"), "driver_complaint": get("driver_complaint"),
            "fault_group": get("group"), "action_taken": get("action_taken"),
            "part_used": get("part_used"),
            "reporting_hr": _to_hours(get("reporting_time")),
            "attend_hr": _to_hours(get("attend_time")),
            "resolving_hr": _to_hours(get("resolving_time")),
            "attended_by": get("attended_by"),
            "trip_loss": get("trip_loss") if "trip_loss" in col_map else None,
            "loss_kms": get("loss_kms"),
            "status": get("status"), "unit_status": get("unit_status"),
        })

    qc = {"file": path.name, "depot": depot, "rows_kept": len(rows),
         "no_breakdown_rows": no_breakdown, "date_month_mismatches_dropped": date_bugs,
         "missing_columns": ", ".join(missing) if missing else ""}
    return rows, qc


def _depot_from_filename(name: str) -> str:
    low = name.lower()
    if "lakadganj" in low:
        return "Lakadganj"
    if "wathoda" in low:
        return "Wathoda"
    if "khapri" in low:
        return "Khapri"
    return "Unknown"


def main() -> None:
    khapri_dir = RAW_DIR / "NTSPL Khapri depo breakdown"
    wathoda_dir = RAW_DIR / "NTSPL Wathoda depo breakdown"
    if not khapri_dir.exists() or not wathoda_dir.exists():
        sys.exit(f"expected breakdown log folders under {RAW_DIR} -- "
                 f"copy 'NTSPL Khapri depo breakdown' and 'NTSPL Wathoda depo breakdown' there first")

    all_rows, all_qc = [], []
    for f in sorted(khapri_dir.glob("*.xlsx")):
        month = _month_from_filename(f.name)
        rows, qc = _read_sheet(f, "Daily Maintenance Report", KHAPRI_COLS, "Khapri", month)
        all_rows += rows
        all_qc.append(qc)

    for f in sorted(wathoda_dir.glob("*.xlsx")):
        month = _month_from_filename(f.name)
        depot = _depot_from_filename(f.name)
        rows, qc = _read_sheet(f, "12M AC", WATHODA_COLS, depot, month)
        all_rows += rows
        all_qc.append(qc)

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"])

    # Fix: one row carries year 2025 instead of 2026 in a file titled "2026" --
    # a single-row fat-finger, not a systematic issue. Correct rather than drop,
    # since everything else about the row (vehicle, complaint) is intact.
    stray = (df["date"].dt.year == 2025)
    n_stray = int(stray.sum())
    df.loc[stray, "date"] = df.loc[stray, "date"].apply(lambda d: d.replace(year=2026))

    # Fix: April-Wathoda and April-Lakadganj share rows -- see module docstring.
    # Keep Wathoda's (the larger, more complete file); drop Lakadganj rows that
    # exactly match (vehicle, date, driver_complaint) on a Wathoda row from the
    # same reporting month.
    key = df["vehicle"] + "|" + df["date"].astype(str) + "|" + df["driver_complaint"].astype(str)
    is_wathoda_apr = (df["depot"] == "Wathoda") & (df["source_file"].str.contains("April", case=False))
    is_lakad_apr = (df["depot"] == "Lakadganj") & (df["source_file"].str.contains("April", case=False))
    wathoda_apr_keys = set(key[is_wathoda_apr])
    drop_mask = is_lakad_apr & key.isin(wathoda_apr_keys)
    n_dropped_dupes = int(drop_mask.sum())
    df = df[~drop_mask].reset_index(drop=True)
    key = key[~drop_mask].reset_index(drop=True)

    df["fault_category"] = df["fault_group"].apply(normalise_fault_group)

    valid_veh = df["vehicle"].str.match(VEH_RE, na=False)
    df.loc[~valid_veh, "vehicle_format_flag"] = "non-standard plate format"

    df["downtime_hours"] = df["resolving_hr"] - df["attend_hr"]
    # a negative duration means resolving-time was logged before attend-time --
    # a data-entry error, not a real negative repair duration. Flag, don't drop.
    df.loc[df["downtime_hours"] < 0, "downtime_hours"] = pd.NA

    df = df.sort_values(["vehicle", "date"]).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    qc_df = pd.DataFrame(all_qc)
    qc_df.to_csv(QC_PATH, index=False)

    print(f"wrote {OUT_PATH}  ({len(df):,} incident rows)")
    print(f"wrote {QC_PATH}  ({len(qc_df)} source files)")
    print()
    print("=== FIXES APPLIED ===")
    print(f"  stray 2025 date corrected to 2026: {n_stray} row(s)")
    print(f"  April Wathoda/Lakadganj duplicate rows dropped: {n_dropped_dupes}")
    print()
    print("=== FAULT CATEGORY (normalised) ===")
    print(df.fault_category.value_counts(dropna=False).to_string())
    print()
    print("=== INGEST QC ===")
    print(qc_df.to_string(index=False))
    print()
    print("=== COVERAGE ===")
    print(f"date range   : {df.date.min().date()} -> {df.date.max().date()}")
    print(f"depots       : {df.depot.value_counts().to_dict()}")
    print(f"vehicles     : {df.vehicle.nunique()}")
    print(f"non-standard plate format rows: {int((~valid_veh).sum())}")
    print()
    print("=== DUPLICATE CHECK (same vehicle+date+complaint across files) ===")
    dup_key = df["vehicle"] + "|" + df["date"].astype(str) + "|" + df["driver_complaint"].astype(str)
    dup_count = dup_key.duplicated(keep=False).sum()
    print(f"rows sharing an identical (vehicle, date, complaint) with another row: {dup_count}")
    if dup_count:
        dups = df[dup_key.duplicated(keep=False)].sort_values(["vehicle", "date"])
        print(dups[["depot", "source_file", "date", "vehicle", "driver_complaint"]]
              .head(20).to_string(index=False))
    print()
    print("=== DOWNTIME (attend -> resolved), where computable ===")
    print(f"rows with a computable downtime: {df.downtime_hours.notna().sum()} / {len(df)}")
    print(df.downtime_hours.describe(percentiles=[.5, .75, .9, .95]).round(2).to_string())
    print()
    print("=== RAW fault_group VALUES THAT FELL INTO Other/Unclassified ===")
    unmatched = df.loc[df.fault_category == "Other/Unclassified", "fault_group"].value_counts()
    print(unmatched.head(20).to_string() if len(unmatched) else "(none)")


if __name__ == "__main__":
    main()
