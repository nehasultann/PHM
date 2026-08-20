"""
Every telemetry parameter vs. every upcoming fault/window this project has
established -- in one grid, instead of scattered across dtc_forecast.py's
single-best-target feature importance and survival_model.py's per-config runs.

WHAT COUNTS AS A "PARAM" AND A "TARGET"
----------------------------------------
Params: the same ~44 curated telemetry features used everywhere else in this
project (thermal dose, cooling gradient, SOC imbalance, trend slopes, ...),
built with vehicle_risk.py's vehicle_features() -- reused, not reimplemented.

Targets, reusing the already-built and already-validated definitions:
  - The 5 binary DTC fault-family targets from dtc_forecast.py (features:
    2026-02-05 -> 05-29; target: fault family occurs at all in the DTC
    window, 05-30 -> 08-11). any_vcu_fault is known NOT forecastable
    (dtc_forecast.py) and is kept in the grid for completeness, clearly
    marked.
  - The survival "event" target from survival_model.py's TELEMETRY_RELEVANT
    config (features: 30 days before 2026-03-01; target: a telemetry-
    relevant breakdown happened before 2026-07-31) -- the only survival
    config that beat chance.
  - "time_to_breakdown_if_event": among ONLY the 23 vehicles that had a
    telemetry-relevant breakdown, does the feature correlate with HOW SOON.
    n=23 is small and this ignores censoring (it's a plain correlation among
    observed events, not a Cox coefficient) -- reported, but flagged hard.

METHOD
------
Spearman rank correlation per (feature, target) pair -- robust to the
skew/outliers everywhere in this telemetry, and works uniformly whether the
target is binary (fault yes/no) or continuous (days to breakdown). Every
target is its own family of ~44 tests, so Benjamini-Hochberg FDR correction
is applied WITHIN each target column, not across the whole grid pooled --
otherwise the weak targets (fewer real positives) would swallow significance
budget from the strong ones. p_fdr < 0.05 is the significance bar reported;
everything else is shown but explicitly marked not significant so a strong-
looking raw rho on n=23 doesn't get mistaken for a finding.

    python correlation_matrix.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.comments import Comment
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

import paths
import vehicle_risk as vr
import dtc_forecast as dtcf
import survival_model as sv

OUT_PATH = paths.OUTPUTS / "16_correlation_matrix.csv"
XLSX_PATH = paths.OUTPUTS / "17_Correlation_Matrix_Report.xlsx"

# display order + short labels for the pivot grid -- narrative order matches README S:9B
TARGET_ORDER = [
    ("charging_current_alarm", "Charging Current\nAlarm"),
    ("any_critical_fault", "Any Critical\nFault"),
    ("any_bms_fault", "Any BMS\nFault"),
    ("cell_balance_alarm", "Cell Balance\nAlarm"),
    ("any_vcu_fault", "Any VCU/CAN\nFault"),
    ("telemetry_relevant_breakdown_event", "Survival Event\n(breakdown y/n)"),
    ("time_to_breakdown_if_event", "Days to Breakdown\n(23 events only)"),
]

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(color="FFFFFF", bold=True)
TITLE_FONT = Font(bold=True, size=14)
SECTION_FONT = Font(bold=True, size=12, color="1F4E78")
BODY_WRAP = Alignment(wrap_text=True, vertical="top")
SIG_BORDER = Border(*(Side(style="medium", color="1F4E78"),) * 4)


def fdr_bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values, same order as input."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out


def candidate_features(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns
            if X[c].notna().mean() > 0.6 and X[c].nunique(dropna=True) > 3
            and not c.startswith(("days_observed", "hours_logged"))]


def correlate_block(X: pd.DataFrame, targets: dict[str, np.ndarray], feats: list[str]) -> pd.DataFrame:
    """targets: {target_name: array aligned to X.index (binary or continuous)}."""
    rows = []
    for tname, y in targets.items():
        y = np.asarray(y, dtype=float)
        mask = ~np.isnan(y)
        pvals, tmp = [], []
        for feat in feats:
            x = X[feat].values.astype(float)
            m = mask & ~np.isnan(x)
            n = int(m.sum())
            if n < 15 or np.nanstd(x[m]) == 0 or np.nanstd(y[m]) == 0:
                continue
            rho, p = spearmanr(x[m], y[m])
            tmp.append({"target": tname, "feature": feat, "rho": rho, "p": p, "n": n})
        if not tmp:
            continue
        p_fdr = fdr_bh([r["p"] for r in tmp])
        for r, pf in zip(tmp, p_fdr):
            r["p_fdr"] = pf
            r["significant"] = pf < 0.05
        rows.extend(tmp)
    return pd.DataFrame(rows)


def build_dtc_block() -> pd.DataFrame:
    daily = vr.load_daily()
    vr.MIN_DAYS_OBSERVED = 20
    X = vr.vehicle_features(daily, dtcf.FEATURE_START, dtcf.FEATURE_END)
    feats = candidate_features(X)

    dtc = pd.read_csv(dtcf.DTC_PATH)
    target_vehicles = dtcf.build_targets(dtc)
    targets = {name: X.index.isin(veh_set).astype(int) for name, veh_set in target_vehicles.items()}

    block = correlate_block(X, targets, feats)
    block["target_kind"] = "DTC fault family (binary: occurs in 05-30 -> 08-11 window)"
    return block


def build_survival_block() -> pd.DataFrame:
    frame = sv.build_survival_frame(sv.TELEMETRY_RELEVANT_CATEGORIES)
    feats = [c for c in frame.columns
             if c not in ("duration", "event") and frame[c].notna().mean() > 0.6
             and frame[c].nunique(dropna=True) > 1
             and not c.startswith(("days_observed", "hours_logged"))]

    event_target = {"telemetry_relevant_breakdown_event": frame["event"].astype(int).values}
    block1 = correlate_block(frame, event_target, feats)
    block1["target_kind"] = "Survival event (binary: telemetry-relevant breakdown before 07-31, n=92)"

    events_only = frame[frame.event]
    duration_target = {"time_to_breakdown_if_event": events_only["duration"].values}
    block2 = correlate_block(events_only, duration_target, feats)
    block2["target_kind"] = f"Days-to-breakdown AMONG THE {len(events_only)} EVENTS ONLY -- ignores censoring, small n, directional only"

    return pd.concat([block1, block2], ignore_index=True)


# --------------------------------------------------------------------------- #
# Excel output
# --------------------------------------------------------------------------- #

def _style_table(ws, df: pd.DataFrame, wrap_cols: list[str] | None = None) -> None:
    for c in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

    wrap_cols = wrap_cols or []
    for i, col in enumerate(df.columns, start=1):
        if col in wrap_cols:
            ws.column_dimensions[get_column_letter(i)].width = 45
        else:
            sample = df[col].astype(str).head(300)
            width = max(len(str(col)), sample.str.len().quantile(0.85) if len(sample) else 10)
            ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 9), 40)

    if len(df):
        ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
        safe = "T_" + "".join(ch if ch.isalnum() else "_" for ch in ws.title)[:25]
        tbl = Table(displayName=safe, ref=ref)
        tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tbl)


def build_readme(wb) -> None:
    ws = wb.create_sheet("Read Me", 0)
    ws["A1"] = "Telemetry Parameter <-> Upcoming Fault Correlation Report"
    ws["A1"].font = TITLE_FONT
    lines = [
        "", "WHAT THIS IS", "",
        "Every one of the ~44 curated telemetry parameters correlated (Spearman "
        "rank) against every upcoming fault/window this project has established: "
        "5 DTC fault-family targets (features Feb 5 - May 29 2026, target = fault "
        "occurs at all in the Jun-Aug DTC window) plus 2 survival targets from the "
        "validated telemetry-relevant breakdown model (features 30 days before "
        "2026-03-01; event = breakdown before 2026-07-31, and days-to-breakdown "
        "among only the 23 vehicles that had one).",
        "", "HOW TO READ THE CORRELATION GRID SHEET", "",
        "Each cell is the Spearman correlation (rho) between that row's parameter "
        "and that column's target. Green = higher parameter value makes the fault "
        "MORE likely / sooner; red = LESS likely / later. Colour intensity = "
        "strength, regardless of significance -- read colour as \"direction and "
        "raw size\" only.",
        "", "A cell in BOLD with a border and a trailing asterisk (*) survived "
        "Benjamini-Hochberg FDR correction at p < 0.05, calculated separately "
        "within each target column (44 tests per column) so a weak target with "
        "few real positives can't steal significance budget from a strong one, "
        "or vice versa. Hover the cell for the exact rho / p_fdr / n.",
        "", "TREAT A BLANK / NON-BOLD CELL AS \"NOT ESTABLISHED\", NOT \"NO "
        "RELATIONSHIP\" -- especially in the two rightmost columns (n=91 and n=23 "
        "respectively). A correlation that looks large there but isn't bold is "
        "very likely noise at that sample size, not a suppressed real effect.",
        "", "SHEETS", "",
        "1. CORRELATION GRID -- the pivot above, one row per parameter.",
        "2. SIGNIFICANT FINDINGS -- only the (parameter, target) pairs that "
        "survived FDR correction, sorted by target then strength.",
        "3. FULL GRID (RAW) -- all 308 tests, every parameter x every target, "
        "long format, filterable.",
        "", "HEADLINE RESULT", "",
        "soc_spread_p95 (SOC imbalance between packs) is the only parameter that "
        "survives correction against three separate fault targets (Charging "
        "Current Alarm, Any Critical fault, Any BMS fault) -- the same signal "
        "independently found by weight recalibration (README S:6.3) and forward "
        "AUC forecasting (README S:9A). soh_min_slope30 (a WORSENING state-of-"
        "health trend, not the level) is a second, smaller, independent signal "
        "specific to cell-balance alarms. Nothing survives for VCU/CAN faults or "
        "either survival target -- see README S:9B for the full write-up.",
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


def build_grid_sheet(wb, full: pd.DataFrame) -> None:
    ws = wb.create_sheet("Correlation Grid")
    target_names = [t for t, _ in TARGET_ORDER if t in full.target.unique()]
    label_map = dict(TARGET_ORDER)

    pivot_rho = full.pivot_table(index="feature", columns="target", values="rho", aggfunc="first")
    pivot_sig = full.pivot_table(index="feature", columns="target", values="significant", aggfunc="first")
    pivot_p = full.pivot_table(index="feature", columns="target", values="p_fdr", aggfunc="first")
    pivot_n = full.pivot_table(index="feature", columns="target", values="n", aggfunc="first")

    # order features by strongest absolute correlation anywhere in the grid --
    # most-interesting-first instead of alphabetical
    feat_order = pivot_rho.reindex(columns=target_names).abs().max(axis=1).sort_values(ascending=False).index

    ws.cell(row=1, column=1, value="Parameter").fill = HEADER_FILL
    ws.cell(row=1, column=1).font = HEADER_FONT
    for j, tname in enumerate(target_names, start=2):
        cell = ws.cell(row=1, column=j, value=label_map[tname])
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 44
    ws.freeze_panes = "B2"
    ws.column_dimensions["A"].width = 32
    for j in range(2, len(target_names) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 16

    for i, feat in enumerate(feat_order, start=2):
        ws.cell(row=i, column=1, value=feat)
        for j, tname in enumerate(target_names, start=2):
            rho = pivot_rho.loc[feat, tname] if tname in pivot_rho.columns else np.nan
            cell = ws.cell(row=i, column=j)
            if pd.isna(rho):
                cell.value = ""
                continue
            sig = bool(pivot_sig.loc[feat, tname]) if tname in pivot_sig.columns else False
            cell.value = round(float(rho), 3)
            cell.alignment = Alignment(horizontal="center")
            if sig:
                cell.font = Font(bold=True)
                cell.border = SIG_BORDER
                cell.number_format = '0.000"*"'
                p_fdr = pivot_p.loc[feat, tname]
                n = pivot_n.loc[feat, tname]
                cell.comment = Comment(
                    f"rho = {rho:+.3f}\np_fdr = {p_fdr:.4f}\nn = {int(n)}\n"
                    "Significant after FDR correction.", "correlation_matrix.py")

    last_row = len(feat_order) + 1
    last_col = len(target_names) + 1
    if last_row > 1:
        rng = f"B2:{get_column_letter(last_col)}{last_row}"
        ws.conditional_formatting.add(rng, ColorScaleRule(
            start_type="num", start_value=-0.5, start_color="F8696B",
            mid_type="num", mid_value=0, mid_color="FFFFFF",
            end_type="num", end_value=0.5, end_color="63BE7B"))


def build_significant_sheet(full: pd.DataFrame) -> pd.DataFrame:
    label_map = dict(TARGET_ORDER)
    sig = full[full.significant].copy()
    sig["Direction"] = np.where(sig.rho > 0, "higher -> MORE likely / sooner", "higher -> LESS likely / later")
    sig["target"] = sig["target"].map(lambda t: label_map.get(t, t).replace("\n", " "))
    sig = sig.sort_values(["target", "rho"], key=lambda s: s.abs() if s.name == "rho" else s, ascending=[True, False])
    out = sig[["target", "feature", "rho", "p_fdr", "n", "Direction"]].round(4)
    out.columns = ["Target", "Parameter", "Correlation (rho)", "P (FDR-corrected)", "n", "Direction"]
    return out


def write_excel(full: pd.DataFrame) -> None:
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)

    build_grid_sheet(wb, full)

    sig_df = build_significant_sheet(full)
    ws_sig = wb.create_sheet("Significant Findings")
    for j, col in enumerate(sig_df.columns, start=1):
        ws_sig.cell(row=1, column=j, value=col)
    for i, (_, row) in enumerate(sig_df.iterrows(), start=2):
        for j, val in enumerate(row, start=1):
            ws_sig.cell(row=i, column=j, value=val)
    _style_table(ws_sig, sig_df)

    full_out = full[["target", "target_kind", "feature", "rho", "p", "p_fdr", "n", "significant"]].round(4).copy()
    full_out.columns = ["Target", "Target Description", "Parameter", "Correlation (rho)",
                        "P (raw)", "P (FDR-corrected)", "n", "Significant"]
    ws_full = wb.create_sheet("Full Grid (raw)")
    for j, col in enumerate(full_out.columns, start=1):
        ws_full.cell(row=1, column=j, value=col)
    for i, (_, row) in enumerate(full_out.iterrows(), start=2):
        for j, val in enumerate(row, start=1):
            ws_full.cell(row=i, column=j, value=val)
    _style_table(ws_full, full_out, wrap_cols=["Target Description"])

    build_readme(wb)
    order = {"Read Me": 0, "Correlation Grid": 1, "Significant Findings": 2, "Full Grid (raw)": 3}
    wb._sheets.sort(key=lambda ws: order.get(ws.title, 99))
    wb.save(XLSX_PATH)
    print(f"wrote {XLSX_PATH}")


def main() -> None:
    print("building DTC fault-family correlations (2026-02-05 -> 05-29 features, 05-30 -> 08-11 targets)...")
    dtc_block = build_dtc_block()
    print("building survival correlations (telemetry-relevant breakdowns, 30d pre-2026-03-01 features)...")
    surv_block = build_survival_block()

    full = pd.concat([dtc_block, surv_block], ignore_index=True)
    full = full.sort_values(["target", "p_fdr"])
    full.round(4).to_csv(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}  ({full.target.nunique()} targets x up to {full.feature.nunique()} features, {len(full)} tests)")
    write_excel(full)

    print("\n=== SIGNIFICANT AFTER FDR CORRECTION (p_fdr < 0.05), BY TARGET ===")
    any_sig = False
    for tname, g in full.groupby("target"):
        sig = g[g.significant].sort_values("rho", key=lambda s: s.abs(), ascending=False)
        kind = g["target_kind"].iloc[0]
        print(f"\n{tname}  [{kind}]")
        if sig.empty:
            print("  (none survive FDR correction)")
            continue
        any_sig = True
        for _, r in sig.iterrows():
            direction = "higher -> MORE likely" if r.rho > 0 else "higher -> LESS likely"
            print(f"  rho={r.rho:+.3f}  p_fdr={r.p_fdr:.4f}  n={int(r.n):3d}  {r.feature:32s} ({direction})")

    if not any_sig:
        print("\nNo (feature, target) pair anywhere in this grid survives FDR correction.")

    print("\n=== TOP 5 RAW CORRELATIONS PER TARGET (regardless of significance -- for context only) ===")
    for tname, g in full.groupby("target"):
        top = g.reindex(g.rho.abs().sort_values(ascending=False).index).head(5)
        print(f"\n{tname}")
        for _, r in top.iterrows():
            flag = "SIG" if r.significant else "ns "
            print(f"  [{flag}] rho={r.rho:+.3f}  p_fdr={r.p_fdr:.4f}  n={int(r.n):3d}  {r.feature}")


if __name__ == "__main__":
    main()
