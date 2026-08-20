"""
Cross-validate the shipped Chronic Thermal Stress Index against DTCs -- the
first ground truth in this project that is independent of both our own
telemetry features AND the maintenance-ticket reporting process.

This is the validation every prior evaluation in this project was missing:
DTCs are raised by the vehicle's own ECU, so agreement here is not circular in
the way training on auto-generated tickets would be.

    python dtc_validate.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import paths

DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
ALARM_INDEX_PATH = paths.OUTPUTS / "07_alarm_index.csv"

# Severity weights mirroring alarm_index.py's philosophy: not every fault code
# carries equal weight. Critical BMS faults (contactor adhesion, precharge,
# over-voltage) matter far more than a Medium HVAC comms blip.
SEVERITY_WEIGHT = {"Critical": 5.0, "High": 2.0, "Medium": 1.0}


def main() -> None:
    dtc = pd.read_csv(DTC_PATH, parse_dates=["first_occurrence", "last_occurrence"])
    idx = pd.read_csv(ALARM_INDEX_PATH, index_col=0)

    dtc["weight"] = dtc.severity.map(SEVERITY_WEIGHT).fillna(1.0)
    per_veh = dtc.groupby("vehicle_number").agg(
        n_faults=("dtc_code", "size"),
        n_distinct_codes=("dtc_code", "nunique"),
        weighted_faults=("weight", "sum"),
        n_critical=("severity", lambda s: (s == "Critical").sum()),
        n_bms=("system", lambda s: (s == "BMS").sum()),
        n_hvac=("system", lambda s: (s == "HVAC").sum()),
    )
    per_veh.index.name = "veh"

    joined = idx.join(per_veh, how="inner")
    for c in ["n_faults", "weighted_faults", "n_critical", "n_bms"]:
        joined[c] = joined[c].fillna(0)
    before = len(joined)
    joined = joined.dropna(subset=["stress_index"])
    print(f"vehicles in both alarm_index and DTC data: {before} "
          f"({before - len(joined)} dropped for missing stress_index)")

    print("\n=== DOES THE STRESS INDEX PREDICT DTC FAULT BURDEN? ===")
    print("(independent ground truth -- raised by the vehicle ECU, not by us)\n")
    rows = []
    for target in ["n_faults", "weighted_faults", "n_critical", "n_bms", "n_hvac"]:
        rho, p = spearmanr(joined.stress_index, joined[target])
        y = (joined[target] > joined[target].median()).astype(int)
        auc = roc_auc_score(y, joined.stress_index) if y.nunique() > 1 else np.nan
        rows.append({"dtc_target": target, "spearman_vs_stress_index": round(rho, 3),
                     "p": f"{p:.1e}", "AUC_above_median": round(auc, 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== SAME TEST, PER COMPONENT OF THE INDEX ===")
    comp_rows = []
    for comp in ["c_thermal", "c_cooling", "c_soc_imbalance", "c_cell_diff"]:
        if comp not in joined.columns:
            continue
        rho, p = spearmanr(joined[comp], joined.weighted_faults)
        comp_rows.append({"component": comp, "spearman_vs_weighted_faults": round(rho, 3),
                          "p": f"{p:.1e}"})
    print(pd.DataFrame(comp_rows).to_string(index=False))

    print("\n=== BAND vs DTC BURDEN (does 'critical' band actually fault more?) ===")
    print(joined.groupby("band").agg(
        vehicles=("stress_index", "size"),
        mean_faults=("n_faults", "mean"),
        mean_weighted=("weighted_faults", "mean"),
        mean_critical_dtc=("n_critical", "mean"),
    ).round(2).to_string())

    print("\n=== TOP 15 STRESS-INDEX VEHICLES: do they actually fault? ===")
    print(joined.sort_values("stress_index", ascending=False).head(15)[
        ["stress_index", "band", "n_faults", "n_critical", "n_bms", "why"]
    ].to_string())

    out = paths.OUTPUTS / "09_dtc_validation.csv"
    joined.round(3).to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
