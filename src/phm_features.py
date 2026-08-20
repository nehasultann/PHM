"""
Phase 1 feature builder for the Nagpur battery PHM project.

Collapses ~236M raw 5-second telemetry rows into one row per vehicle-day.

Design decisions (all driven by the data audit, see notebook section 1):
  * `event_datetime` is the day key, NOT gps_time. gps_time carries rare corrupt
    values (epoch-0, year-2038, year-1032, year-9032); event_datetime is clean.
  * Exact zeros in voltage / SOC / SOH / temperature / cell-volt are sentinels for
    "no data", not readings, and are scrubbed to NaN. Current is NOT scrubbed --
    11% exact-zero there is genuine (vehicle at rest).
  * Aggregations use percentiles, never max. A single dropout row makes `max`
    meaningless (this inverted an entire analysis before it was caught).
  * Thermal dose is Arrhenius-weighted: damage rate doubles per +10 deg C above a
    30 deg C reference. Grounded in degradation kinetics, not a fitted curve.
  * Every dose feature is also emitted as a RATE (per logged hour). Raw uptime is
    inversely correlated with risk (vehicles logging fewer hours are already
    off-road), so un-normalised sums encode that confound.

Usage:
    from phm_features import build_feature_table
    df = build_feature_table()          # cached to daily_features.parquet
"""

from __future__ import annotations

import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import paths

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #

# Legacy local extract, left at repo root -- 10,000+ small files, not worth an
# OneDrive re-sync to relocate. Superseded by s3_features.py (see README §3.2).
TELEMETRY_ROOT = paths.TELEMETRY_ROOT_LEGACY
CACHE_PATH = paths.DATA_PROCESSED / "daily_features.parquet"

PACKS = ("a", "b", "c")
SAMPLE_SECONDS = 5.0          # nominal telemetry cadence
MAX_GAP_SECONDS = 60.0        # cap dt so long dropouts don't inflate integrals
T_REFERENCE = 30.0            # Arrhenius reference temperature, deg C
T_DOUBLING = 10.0             # damage rate doubles per this many deg C

# thresholds carried over from the incumbent rule system (domain knowledge from
# the BMS/OEM side -- validated as predictive in the exposure analysis)
T_THRESHOLD = 41.0            # deg C
CELL_DELTA_THRESHOLD = 0.05   # V, pack max-cell minus min-cell
SOC_SPREAD_THRESHOLD = 10.0   # percentage points between packs

# plausible unix-epoch window for this dataset
TS_MIN = pd.Timestamp("2025-01-01").timestamp()
TS_MAX = pd.Timestamp("2027-01-01").timestamp()

_VEH_PATTERN = re.compile(r"registration_number=([A-Z0-9]+)")

# columns that must be scrubbed of sentinel zeros
_ZERO_SENTINEL = (
    [f"{p}_battery_pack_voltage" for p in PACKS]
    + [f"{p}_battery_pack_soc" for p in PACKS]
    + [f"{p}_max_cell_volt" for p in PACKS]
    + [f"{p}_min_cell_volt" for p in PACKS]
    + [f"{p}_cell_temperature_highest" for p in PACKS]
    + [f"{p}_cell_temperature_lowest" for p in PACKS]
    + [f"soh_{p}_battery" for p in PACKS]
)

READ_COLUMNS = (
    ["gps_time", "event_datetime"]
    + [f"{p}_battery_pack_current" for p in PACKS]
    + _ZERO_SENTINEL
    + ["charging_status_1", "charging_status_2",
       "charger_gun_detected_1", "charger_gun_detected_2"]
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _vehicle_of(path: str) -> str:
    return _VEH_PATTERN.search(path.replace("\\", "/")).group(1)


def _p(series: pd.Series, q: float) -> float:
    """Percentile that tolerates all-NaN groups."""
    return series.quantile(q) if series.notna().any() else np.nan


def _nanmax_rows(arr: np.ndarray) -> np.ndarray:
    """Row-wise nanmax that returns NaN for all-NaN rows without warning."""
    all_nan = np.isnan(arr).all(axis=1)
    out = np.full(arr.shape[0], np.nan)
    if (~all_nan).any():
        out[~all_nan] = np.nanmax(arr[~all_nan], axis=1)
    return out


def _load_vehicle(veh_dir: str) -> pd.DataFrame | None:
    """Read every parquet part for one vehicle, clean it, return sorted rows."""
    files = glob.glob(os.path.join(veh_dir, "*.parquet"))
    if not files:
        return None

    frames = [pq.read_table(f, columns=READ_COLUMNS).to_pandas() for f in files]
    df = pd.concat(frames, ignore_index=True)

    df["ts"] = pd.to_numeric(df["gps_time"], errors="coerce")
    df = df[(df["ts"] >= TS_MIN) & (df["ts"] <= TS_MAX)]
    if df.empty:
        return None

    # parts are not time-ordered and overlap; 8% duplicate timestamps observed
    df = df.sort_values("ts").drop_duplicates("ts", keep="first").reset_index(drop=True)

    for col in _ZERO_SENTINEL:
        df.loc[df[col] == 0, col] = np.nan

    for col in ("charging_status_1", "charging_status_2",
                "charger_gun_detected_1", "charger_gun_detected_2"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["dt"] = df["ts"].diff().clip(lower=0, upper=MAX_GAP_SECONDS).fillna(SAMPLE_SECONDS)
    return df


def _row_level_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Signals computed per telemetry sample, before daily aggregation."""
    t_hi = df[[f"{p}_cell_temperature_highest" for p in PACKS]]
    t_lo = df[[f"{p}_cell_temperature_lowest" for p in PACKS]]
    soc = df[[f"{p}_battery_pack_soc" for p in PACKS]]
    soh = df[[f"soh_{p}_battery" for p in PACKS]]
    cur = df[[f"{p}_battery_pack_current" for p in PACKS]]

    out = pd.DataFrame(index=df.index)
    out["day"] = df["event_datetime"]
    out["dt"] = df["dt"]

    # ---- thermal ----
    out["tmax"] = t_hi.max(axis=1)
    out["tmin"] = t_lo.min(axis=1)
    # within-pack spread: proxy for cooling-circuit health (BCS gas loss shows here).
    # nanmax, not max -- one NaN pack must not blank the whole row.
    out["tgrad"] = _nanmax_rows(t_hi.to_numpy() - t_lo.to_numpy())
    # between-pack spread: isolates a single failing pack
    out["tpack_spread"] = t_hi.max(axis=1) - t_hi.min(axis=1)
    out["arr_rate"] = np.power(2.0, (out["tmax"] - T_REFERENCE) / T_DOUBLING)

    # ---- imbalance ----
    out["soc_spread"] = soc.max(axis=1) - soc.min(axis=1)
    cell_delta = np.column_stack(
        [df[f"{p}_max_cell_volt"].to_numpy() - df[f"{p}_min_cell_volt"].to_numpy()
         for p in PACKS]
    )
    out["cell_delta"] = _nanmax_rows(cell_delta)
    out["soh_min"] = soh.min(axis=1)
    out["soh_spread"] = soh.max(axis=1) - soh.min(axis=1)

    # ---- electrical ----
    # sign convention confirmed against charging_status: positive = charging
    out["cur_total"] = cur.sum(axis=1, min_count=1)
    out["cur_abs"] = out["cur_total"].abs()
    out["v_mean"] = df[[f"{p}_battery_pack_voltage" for p in PACKS]].mean(axis=1)
    out["soc_mean"] = soc.mean(axis=1)

    # ---- state flags ----
    out["charging"] = (
        (df["charging_status_1"] == 1) | (df["charging_status_2"] == 1)
    ).astype(float)
    out["gun_any"] = (
        (df["charger_gun_detected_1"] == 1) | (df["charger_gun_detected_2"] == 1)
    ).astype(float)
    out["resting"] = (out["cur_abs"] < 2).astype(float)

    # ---- exposure indicators (dose numerators) ----
    out["exc_t41"] = (out["tmax"] > T_THRESHOLD).astype(float)
    out["exc_t45"] = (out["tmax"] > 45).astype(float)
    out["exc_cd05"] = (out["cell_delta"] > CELL_DELTA_THRESHOLD).astype(float)
    out["exc_cd15"] = (out["cell_delta"] > 0.15).astype(float)
    out["exc_soc10"] = (out["soc_spread"] > SOC_SPREAD_THRESHOLD).astype(float)

    # ---- throughput (charge separated from discharge) ----
    ah = out["cur_total"] * out["dt"] / 3600.0
    out["ah_charged"] = ah.clip(lower=0)
    out["ah_discharged"] = (-ah).clip(lower=0)
    return out


def _aggregate_days(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per day. Time-weighted exposure, percentile-based levels."""
    minutes = rows["dt"] / 60.0

    weighted = pd.DataFrame({
        "day": rows["day"],
        "seconds": rows["dt"],
        "min_t41": rows["exc_t41"] * minutes,
        "min_t45": rows["exc_t45"] * minutes,
        "min_cd05": rows["exc_cd05"] * minutes,
        "min_cd15": rows["exc_cd15"] * minutes,
        "min_soc10": rows["exc_soc10"] * minutes,
        "min_charging": rows["charging"] * minutes,
        "min_resting": rows["resting"] * minutes,
        "arr_dose": rows["arr_rate"] * minutes,
        "ah_charged": rows["ah_charged"],
        "ah_discharged": rows["ah_discharged"],
    })
    sums = weighted.groupby("day").sum()
    sums["hours_logged"] = sums.pop("seconds") / 3600.0

    # Vectorised quantiles: three groupby passes instead of one .apply per column.
    # .apply here was ~4x slower over 246 vehicles x 169 days.
    grp = rows.groupby("day")
    qcols = ["tmax", "tgrad", "tpack_spread", "soc_spread", "cell_delta",
             "soh_min", "soh_spread", "cur_abs", "soc_mean"]
    q05 = grp[qcols].quantile(0.05)
    q95 = grp[qcols].quantile(0.95)
    q50 = grp[["tmax"]].quantile(0.50)
    q99 = grp[["tmax", "soc_mean"]].quantile(0.99)
    q01 = grp[["soc_mean"]].quantile(0.01)

    levels = pd.DataFrame({
        "n_samples": grp.size(),
        "tmax_p50": q50["tmax"],
        "tmax_p95": q95["tmax"],
        "tmax_p99": q99["tmax"],
        "tgrad_p95": q95["tgrad"],
        "tpack_spread_p95": q95["tpack_spread"],
        "soc_spread_p95": q95["soc_spread"],
        "cell_delta_p95": q95["cell_delta"],
        "soh_min": q05["soh_min"],
        "soh_spread_p95": q95["soh_spread"],
        "cur_abs_p95": q95["cur_abs"],
        "soc_mean": grp["soc_mean"].mean(),
        "soc_min": q01["soc_mean"],
        "soc_max": q99["soc_mean"],
        "v_mean": grp["v_mean"].mean(),
        "null_frac": grp["tmax"].apply(lambda s: s.isna().mean()),
    })

    day = sums.join(levels)
    day["dod"] = day["soc_max"] - day["soc_min"]

    # charging sessions: count rising edges of the charging flag within the day
    edges = rows.assign(prev=rows["charging"].shift(fill_value=0))
    edges["start"] = ((edges["charging"] == 1) & (edges["prev"] == 0)).astype(int)
    day["n_charge_sessions"] = edges.groupby("day")["start"].sum()

    return day.reset_index()


def _build_one(veh_dir: str) -> pd.DataFrame | None:
    try:
        raw = _load_vehicle(veh_dir)
        if raw is None or raw.empty:
            return None
        day = _aggregate_days(_row_level_derived(raw))
        day.insert(0, "veh", _vehicle_of(veh_dir))
        return day
    except Exception as exc:                                  # noqa: BLE001
        print(f"[warn] {veh_dir}: {type(exc).__name__}: {exc}")
        return None


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def build_feature_table(refresh: bool = False, workers: int = 6) -> pd.DataFrame:
    """Build (or load from cache) the vehicle-day feature table."""
    if os.path.exists(CACHE_PATH) and not refresh:
        return pd.read_parquet(CACHE_PATH)

    dirs = sorted(glob.glob(os.path.join(TELEMETRY_ROOT, "registration_number=*")))
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for p in pool.map(_build_one, dirs) if p is not None]

    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.to_datetime(df["day"])
    df = df.sort_values(["veh", "day"]).reset_index(drop=True)

    # rates: normalise every dose by logged hours so uptime is not encoded
    hours = df["hours_logged"].replace(0, np.nan)
    for col in ("min_t41", "min_t45", "min_cd05", "min_cd15", "min_soc10", "arr_dose"):
        df[f"{col}_rate"] = df[col] / hours
    df["ah_throughput"] = df["ah_charged"] + df["ah_discharged"]

    df.to_parquet(CACHE_PATH, index=False)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (7, 30),
) -> pd.DataFrame:
    """Trailing-window aggregates per vehicle. Strictly backward-looking."""
    base_rate = ["min_t41_rate", "min_t45_rate", "min_cd05_rate",
                 "min_soc10_rate", "arr_dose_rate"]
    base_level = ["tmax_p95", "tmax_p99", "tgrad_p95", "tpack_spread_p95",
                  "soc_spread_p95", "cell_delta_p95", "soh_min", "cur_abs_p95",
                  "dod", "ah_throughput"]

    out = []
    for veh, g in df.groupby("veh", sort=False):
        g = g.sort_values("day").set_index("day")
        acc = pd.DataFrame(index=g.index)
        acc["veh"] = veh

        for w in windows:
            win = f"{w}D"
            acc[f"hours_logged_{w}d"] = g["hours_logged"].rolling(win).sum()
            for col in base_rate:
                acc[f"{col}_{w}d"] = g[col].rolling(win).mean()
            for col in base_level:
                acc[f"{col}_{w}d"] = g[col].rolling(win).mean()

        # trend: short window versus long window (change matters more than level)
        if len(windows) >= 2:
            short, long = windows[0], windows[-1]
            for col in base_rate + base_level:
                acc[f"{col}_trend"] = acc[f"{col}_{short}d"] - acc[f"{col}_{long}d"]

        acc["days_observed"] = np.arange(1, len(g) + 1)
        out.append(acc.reset_index())

    roll = pd.concat(out, ignore_index=True)
    return df.merge(roll, on=["veh", "day"], how="left")


def add_fleet_relative(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Z-score each vehicle against the fleet ON THE SAME DAY.

    Controls for shared conditions (season, ambient weather) without needing an
    ambient temperature channel -- which this dataset does not have.
    """
    if cols is None:
        cols = [c for c in df.columns if c.endswith(("_30d", "_7d"))]
    out = df.copy()
    for col in cols:
        grp = out.groupby("day")[col]
        mu, sd = grp.transform("mean"), grp.transform("std")
        out[f"{col}_z"] = (out[col] - mu) / sd.replace(0, np.nan)
    return out


if __name__ == "__main__":
    table = build_feature_table(refresh=True)
    print(f"vehicle-days : {len(table):,}")
    print(f"vehicles     : {table.veh.nunique()}")
    print(f"date range   : {table.day.min().date()} -> {table.day.max().date()}")
    print(f"columns      : {len(table.columns)}")
    print(table.head().to_string())
