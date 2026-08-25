"""
The pipeline DAG -- which script produces which artifact, and in what order.

WHY THIS EXISTS
---------------
Until now this project was 30 standalone scripts, each with its own __main__,
run by hand in an order that lived only in someone's memory. That produced the
exact failure this module is built to end: outputs/ held files written between
Aug 10 and Aug 20, by code that had since changed, with no way to tell which
of them were still consistent with the code that claims to produce them.
20_PHM_Master_Report.xlsx was older than the 23_dtc_recurrence_by_fault_type.csv
it is supposed to incorporate.

Every stage below declares its script, its inputs and its outputs. From that:
  * execution order is derived (topological sort), not remembered;
  * staleness is computed (an output older than its script or its inputs);
  * a manifest is written recording exactly what ran, against what, with which
    commit and which script hash.

ADDING A STAGE
--------------
Add one Stage() entry. Do not add ordering by hand -- declare inputs/outputs
truthfully and the sort will place it. If a stage reaches the network or needs
credentials, set needs_creds=True so it is skipped by default; the modelling
and reporting half of the pipeline must stay runnable offline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import paths

# Paths are declared relative to ROOT so the manifest is portable between
# machines (the absolute prefix is a OneDrive path and differs per user).
P = "data/processed"
O = "outputs"


@dataclass(frozen=True)
class Stage:
    name: str
    script: str                              # relative to src/
    outputs: tuple[str, ...] = ()            # relative to ROOT
    inputs: tuple[str, ...] = ()             # relative to ROOT
    needs_creds: bool = False                # reaches S3 / the webhook API
    default: bool = True                     # part of a plain `run_all.py`
    note: str = ""

    @property
    def script_path(self) -> Path:
        return paths.ROOT / "src" / self.script


# --------------------------------------------------------------------------- #
# STAGE 1 -- INGEST. Everything with needs_creds=True is skipped unless
# --with-ingest is passed; they need AWS credentials or TRANSVOLT_WEBHOOK_TOKEN.
# --------------------------------------------------------------------------- #
INGEST = [
    Stage("s3_features", "s3_features.py",
          outputs=(f"{P}/daily_features_s3.parquet",),
          needs_creds=True,
          note="182 days of BMS telemetry from S3 -> vehicle-day features"),
    Stage("dtc_summary", "dtc_summary.py",
          outputs=(f"{P}/dtc_summary.csv",),
          needs_creds=True,
          note="ECU fault codes via /api/events-summary"),
    Stage("esc_ingest", "esc_ingest.py",
          outputs=(f"{P}/esc_daily.parquet",),
          needs_creds=True,
          note="daily energy / distance / efficiency"),
    Stage("breakdown_ingest", "breakdown_ingest.py",
          inputs=("data/raw/breakdown_logs",),
          outputs=(f"{P}/breakdown_events.csv", f"{O}/12_breakdown_ingest_qc.csv"),
          note="depot Excel logs -> the only real repair-event table; runs offline"),
    Stage("phm_features", "phm_features.py",
          outputs=(f"{P}/daily_features.parquet",),
          default=False,
          note="LEGACY -- superseded by s3_features.py (33-col local extract)"),
]

# --------------------------------------------------------------------------- #
# STAGE 2 -- MODELS
# --------------------------------------------------------------------------- #
MODELS = [
    Stage("phase2_energy", "phase2_energy.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/esc_daily.parquet"),
          outputs=(f"{O}/03_efficiency_drift.csv",),
          note="energy-feature join; efficiency drift is flagged CAUTION downstream"),
    Stage("vehicle_risk", "vehicle_risk.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/esc_daily.parquet",
                  f"{P}/ambient_nagpur.csv"),
          outputs=(f"{O}/04_vehicle_risk_ranking.csv",),
          note="ticket-target propensity; ambient is served from its cache offline"),
    Stage("alarm_propensity", "alarm_propensity.py",
          inputs=(f"{P}/daily_features_s3.parquet",),
          outputs=(f"{O}/05_alarm_propensity_ranking.csv",)),
    Stage("thermal_residual", "thermal_residual.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/ambient_nagpur.csv"),
          outputs=(f"{O}/06_thermal_residual_ranking.csv",)),
    Stage("alarm_index", "alarm_index.py",
          inputs=(f"{P}/daily_features_s3.parquet",),
          outputs=(f"{O}/07_alarm_index.csv",),
          note="THE SHIPPED RANKING -- v2 weights, recalibrated against DTCs"),
    Stage("dtc_validate", "dtc_validate.py",
          inputs=(f"{O}/07_alarm_index.csv", f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/09_dtc_validation.csv",)),
    Stage("dtc_propensity", "dtc_propensity.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/10_dtc_propensity_ranking.csv",)),
    Stage("dtc_forecast", "dtc_forecast.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/dtc_summary.csv",
                  f"{P}/mcu_daily_features.parquet"),
          outputs=(f"{O}/11_dtc_forecast_by_fault_type.csv",),
          note="candidate features now include MCU telemetry and within-vehicle pack asymmetry"),
    Stage("survival_model", "survival_model.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/breakdown_events.csv",
                  f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/13_survival_rul_any_breakdown__incl__tyre_accident_steer.csv",
                   f"{O}/14_survival_rul_telemetry_relevant_breakdowns_only__hv_b.csv",
                   f"{O}/25_survival_rul_critical_dtc_first_occurrence____denser_.csv"),
          note="+ a second, denser event stream: first Critical DTC vs. the breakdown log"),
    Stage("correlation_matrix", "correlation_matrix.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/dtc_summary.csv",
                  f"{P}/breakdown_events.csv"),
          outputs=(f"{O}/16_correlation_matrix.csv",
                   f"{O}/17_Correlation_Matrix_Report.xlsx")),
    Stage("dtc_survival", "dtc_survival.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/19_dtc_survival_by_fault_type.csv",),
          note="time-to-FIRST-occurrence per fault family"),
    Stage("fault_network", "fault_network.py",
          inputs=(f"{P}/dtc_summary.csv", f"{P}/breakdown_events.csv"),
          outputs=(f"{O}/21_vehicle_fault_clusters.csv",
                   f"{O}/22_dtc_breakdown_associations.csv")),
    Stage("dtc_recurrence", "dtc_recurrence.py",
          inputs=(f"{P}/daily_features_s3.parquet", f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/23_dtc_recurrence_by_fault_type.csv",),
          note="time-to-NEXT-occurrence for chronic vehicles; complements dtc_survival"),
]

# --------------------------------------------------------------------------- #
# STAGE 3 -- REPORTS. Pure assembly from the CSVs above; cheap, and the part
# that must never be stale, because these are the files people actually open.
# --------------------------------------------------------------------------- #
REPORTS = [
    Stage("export_excel", "export_excel.py",
          inputs=(f"{O}/03_efficiency_drift.csv", f"{O}/04_vehicle_risk_ranking.csv",
                  f"{O}/05_alarm_propensity_ranking.csv",
                  f"{O}/06_thermal_residual_ranking.csv",
                  f"{O}/07_alarm_index.csv", f"{O}/09_dtc_validation.csv",
                  f"{O}/10_dtc_propensity_ranking.csv", f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/08_PHM_Results.xlsx",)),
    Stage("export_fleet_report", "export_fleet_report.py",
          inputs=(f"{O}/07_alarm_index.csv", f"{O}/11_dtc_forecast_by_fault_type.csv",
                  f"{O}/14_survival_rul_telemetry_relevant_breakdowns_only__hv_b.csv",
                  f"{O}/19_dtc_survival_by_fault_type.csv",
                  f"{P}/dtc_summary.csv", f"{P}/breakdown_events.csv"),
          outputs=(f"{O}/15_Fleet_Risk_Report.xlsx",)),
    Stage("export_upcoming_forecast", "export_upcoming_forecast.py",
          inputs=(f"{O}/11_dtc_forecast_by_fault_type.csv",
                  f"{O}/14_survival_rul_telemetry_relevant_breakdowns_only__hv_b.csv",
                  f"{P}/dtc_summary.csv"),
          outputs=(f"{O}/18_Upcoming_Fault_Forecast.xlsx",)),
    Stage("export_master_report", "export_master_report.py",
          inputs=(f"{O}/15_Fleet_Risk_Report.xlsx", f"{O}/17_Correlation_Matrix_Report.xlsx",
                  f"{O}/18_Upcoming_Fault_Forecast.xlsx", f"{O}/08_PHM_Results.xlsx",
                  f"{O}/19_dtc_survival_by_fault_type.csv"),
          outputs=(f"{O}/20_PHM_Master_Report.xlsx",),
          note="the single deliverable; assembles, never recomputes"),
]

# --------------------------------------------------------------------------- #
# ADVISORY -- run on demand. These print findings rather than writing an
# artifact, so staleness is meaningless for them and they are not in the
# default run.
# --------------------------------------------------------------------------- #
ADVISORY = [
    Stage("recalibrate_weights", "recalibrate_weights.py",
          inputs=(f"{O}/09_dtc_validation.csv",), default=False,
          note="re-fits alarm_index weights; prints only. Re-run as DTC history grows"),
    Stage("phase2_eval", "phase2_eval.py", default=False,
          note="does the cooling/insulation feature set beat Phase 1? prints only"),
    Stage("dtc_survival_timevarying", "dtc_survival_timevarying.py", default=False,
          note="time-varying-covariate comparison; prints only"),
    Stage("validate_predictions", "validate_predictions.py", default=False,
          note="PROSPECTIVE check of frozen predictions/ snapshots against fresh DTC data"),
]

STAGES: list[Stage] = INGEST + MODELS + REPORTS + ADVISORY

# Produced by notebooks/phase1_health_index.ipynb, not by any script. Recorded
# so `--check` can report on them honestly instead of pretending they are
# unmanaged.
NOTEBOOK_OUTPUTS = (f"{O}/01_phase1_worklist.csv", f"{O}/02_phase1_stale_vehicles.csv")

MANIFEST_PATH = paths.OUTPUTS / "manifest.json"

# data/raw holds a 14.6 GB raw telemetry dump. Never hash a file that size.
MAX_HASH_BYTES = 256 * 1024 * 1024


def by_name(name: str) -> Stage:
    for s in STAGES:
        if s.name == name:
            return s
    raise KeyError(f"no such stage: {name!r} "
                   f"(have: {', '.join(s.name for s in STAGES)})")


def topo_sort(stages: list[Stage]) -> list[Stage]:
    """Order stages so every producer runs before its consumers.

    Edges come from the declared inputs/outputs, so ordering is a consequence
    of the declarations rather than a hand-maintained list that can drift.
    """
    producer: dict[str, str] = {}
    for s in stages:
        for o in s.outputs:
            producer[o] = s.name

    deps: dict[str, set[str]] = {}
    for s in stages:
        deps[s.name] = {producer[i] for i in s.inputs
                        if i in producer and producer[i] != s.name}

    declaration_order = [s.name for s in stages]
    ordered: list[Stage] = []
    seen: set[str] = set()
    remaining = {s.name: s for s in stages}
    while remaining:
        ready = [n for n in remaining if deps[n] <= seen]
        if not ready:
            # A cycle cannot happen with the current DAG, but failing loudly
            # beats emitting a silently wrong order if someone adds one.
            raise RuntimeError(f"dependency cycle among: {sorted(remaining)}")
        ready.sort(key=declaration_order.index)
        for n in ready:
            ordered.append(remaining.pop(n))
            seen.add(n)
    return ordered


def sha256(path: Path) -> str | None:
    """Hash a file, refusing anything absurdly large (see MAX_HASH_BYTES).

    Never raises. This repository lives in a OneDrive-synced folder, where the
    sync client takes transient exclusive locks on files it is uploading -- so
    a file that exists and is perfectly valid can still refuse to open for a
    second or two. Bookkeeping must not be able to kill a run that otherwise
    succeeded, so a lock is reported as a value rather than thrown.
    """
    if not path.exists() or path.is_dir():
        return None
    try:
        size = path.stat().st_size
        if size > MAX_HASH_BYTES:
            return f"skipped-too-large:{size}"
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except (PermissionError, OSError) as e:
        return f"unreadable:{type(e).__name__}"


def mtime(rel: str) -> float | None:
    """Modification time of a file, or the newest file inside a directory."""
    p = paths.ROOT / rel
    if not p.exists():
        return None
    if p.is_dir():
        times = [f.stat().st_mtime for f in p.rglob("*") if f.is_file()]
        return max(times) if times else None
    return p.stat().st_mtime


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def stage_status(s: Stage, manifest: dict) -> tuple[str, str]:
    """(status, reason). Status is OK / STALE / MISSING / NO-ARTIFACT.

    Two independent staleness tests, because each catches what the other
    misses:
      mtime  -- works with no manifest at all, which is the situation on a
                first run against an existing outputs/ directory;
      hash   -- survives a `touch`, and catches an output regenerated by a
                script that has since been edited.
    """
    if not s.outputs:
        return "NO-ARTIFACT", "prints results, writes nothing"

    missing = [o for o in s.outputs if not (paths.ROOT / o).exists()]
    if missing:
        return "MISSING", f"never produced: {', '.join(missing)}"

    out_m = min(m for o in s.outputs if (m := mtime(o)) is not None)
    script_m = s.script_path.stat().st_mtime if s.script_path.exists() else 0.0

    if script_m > out_m:
        return "STALE", f"{s.script} edited after its output was written"

    newer = [i for i in s.inputs if (m := mtime(i)) is not None and m > out_m]
    if newer:
        return "STALE", f"input newer than output: {', '.join(newer)}"

    recorded = manifest.get("stages", {}).get(s.name, {})
    if recorded and recorded.get("script_sha256") != sha256(s.script_path):
        return "STALE", f"{s.script} changed since the manifested run"

    return "OK", "up to date"
