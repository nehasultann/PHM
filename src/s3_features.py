"""
Vehicle-day feature builder over the FULL S3 history.

Source: s3://transvolt-mvp-bucket-ap-south-1/eka_raw_parsed_bms/event_date=*/
        5,449 objects, 7.67 GB, 182 days (2026-02-05 -> 2026-08-03), no gaps.

This supersedes phm_features.py, which read the local 33-column extract. S3
carries 50 columns; the 17 extra ones are the channels the local extract dropped:

    a/b/c_coolant_temp_in, a/b/c_coolant_temp_out   <- cooling circuit, direct
    a/b/c_insulation_value                          <- insulation_failure alarms
    a/b/c_main_contactors_status                    <- contactor weld failures
    charging_current_1/2, charger_voltage_1         <- charger-side faults
    hvil_monitoring_status                          <- HV interlock

Partitioning differs: local was registration_number=*, S3 is event_date=*. A day
partition is self-contained, so (vehicle, day) aggregation is exact within a day.
Only cross-midnight charging sessions are split, which is acceptable for
day-grain features.

Audit decisions carried over unchanged from phm_features.py:
  * event_datetime is the day key -- gps_time still carries epoch-0 corruption.
  * Exact zeros in V/SOC/SOH/T/cell-volt are sentinels; current's zeros are real.
  * Percentiles, never max -- one dropout row makes max meaningless.
  * Arrhenius-weighted thermal dose; every dose also emitted as a rate per hour.

New in this module -- the cooling-circuit group. Coolant delta-T is quantised to
1 C while averaging only +0.3..+0.7 C, so per-sample delta-T is mostly
quantisation noise. It is therefore aggregated over thousands of samples per
vehicle-day, and computed ONLY under meaningful load, where heat rejection is
physically meaningful.

    python s3_features.py --workers 8
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import boto3
import numpy as np
import pandas as pd

import paths

BUCKET = "transvolt-mvp-bucket-ap-south-1"
PREFIX = "eka_raw_parsed_bms/"
REGION = "ap-south-1"
INVENTORY = paths.DATA_RAW / "s3_inventory.csv"
# v2: schema gained the per-pack soc_dev_{a,b,c}_mean columns (within-vehicle
# pack asymmetry, see README). Versioned rather than overwritten in place --
# the old cache lacks those columns, and build_day() trusts cache presence
# blindly, so reusing the same dir would silently ship the old schema.
CACHE_DIR = paths.DATA_CACHE / "s3_daily_cache_v2"
OUTPUT = paths.DATA_PROCESSED / "daily_features_s3.parquet"

PACKS = ("a", "b", "c")
SAMPLE_SECONDS = 5.0
MAX_GAP_SECONDS = 60.0
T_REFERENCE, T_DOUBLING = 30.0, 10.0
T_THRESHOLD = 41.0
CELL_DELTA_THRESHOLD = 0.05
SOC_SPREAD_THRESHOLD = 10.0
LOAD_AMPS = 20.0          # |current| above which coolant delta-T is meaningful

TS_MIN = pd.Timestamp("2025-01-01").timestamp()
TS_MAX = pd.Timestamp("2027-01-01").timestamp()

# columns whose exact zero means "no data"
ZERO_SENTINEL = (
    [f"{p}_battery_pack_voltage" for p in PACKS]
    + [f"{p}_battery_pack_soc" for p in PACKS]
    + [f"{p}_max_cell_volt" for p in PACKS]
    + [f"{p}_min_cell_volt" for p in PACKS]
    + [f"{p}_cell_temperature_highest" for p in PACKS]
    + [f"{p}_cell_temperature_lowest" for p in PACKS]
    + [f"soh_{p}_battery" for p in PACKS]
)
# coolant floors at -10 (sensor sentinel) and 0 is implausible for Nagpur Feb-Aug
COOLANT_COLS = ([f"{p}_coolant_temp_in" for p in PACKS]
                + [f"{p}_coolant_temp_out" for p in PACKS])

READ_COLUMNS = (
    ["registration_number", "gps_time", "event_datetime"]
    + [f"{p}_battery_pack_current" for p in PACKS]
    + ZERO_SENTINEL
    + COOLANT_COLS
    + [f"{p}_insulation_value" for p in PACKS]
    + [f"{p}_main_contactors_status" for p in PACKS]
    + ["charging_status_1", "charging_status_2",
       "charger_gun_detected_1", "charger_gun_detected_2",
       "charging_current_1", "charging_current_2", "charger_voltage_1",
       "hvil_monitoring_status"]
)


def _nanmax_rows(arr: np.ndarray) -> np.ndarray:
    all_nan = np.isnan(arr).all(axis=1)
    out = np.full(arr.shape[0], np.nan)
    if (~all_nan).any():
        out[~all_nan] = np.nanmax(arr[~all_nan], axis=1)
    return out


def _read_day(keys: list[str]) -> pd.DataFrame | None:
    s3 = boto3.client("s3", region_name=REGION)
    frames = []
    for k in keys:
        body = s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()
        if body[:4] != b"PAR1":          # Athena unload writes no extension
            continue
        d = pd.read_parquet(io.BytesIO(body))
        keep = [c for c in READ_COLUMNS if c in d.columns]
        frames.append(d[keep])
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = pd.to_numeric(df["gps_time"], errors="coerce")
    df = df[(df.ts >= TS_MIN) & (df.ts <= TS_MAX)]
    if df.empty:
        return df
    df = (df.sort_values(["registration_number", "ts"])
            .drop_duplicates(["registration_number", "ts"], keep="first"))
    for c in ZERO_SENTINEL:
        if c in df.columns:
            df.loc[df[c] == 0, c] = np.nan
    for c in COOLANT_COLS:
        if c in df.columns:
            df.loc[df[c] <= -10, c] = np.nan
            df.loc[df[c] == 0, c] = np.nan
    for c in ("charging_status_1", "charging_status_2", "charger_gun_detected_1",
              "charger_gun_detected_2", "hvil_monitoring_status"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["dt"] = (df.groupby("registration_number").ts.diff()
                  .clip(lower=0, upper=MAX_GAP_SECONDS).fillna(SAMPLE_SECONDS))
    return df


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    t_hi = df[[f"{p}_cell_temperature_highest" for p in PACKS]]
    t_lo = df[[f"{p}_cell_temperature_lowest" for p in PACKS]]
    soc = df[[f"{p}_battery_pack_soc" for p in PACKS]]
    soh = df[[f"soh_{p}_battery" for p in PACKS]]
    cur = df[[f"{p}_battery_pack_current" for p in PACKS]]

    o = pd.DataFrame(index=df.index)
    o["veh"] = df["registration_number"]
    o["day"] = df["event_datetime"]
    o["dt"] = df["dt"]

    # ---- thermal (unchanged) ----
    o["tmax"] = t_hi.max(axis=1)
    o["tgrad"] = _nanmax_rows(t_hi.to_numpy() - t_lo.to_numpy())
    o["tpack_spread"] = t_hi.max(axis=1) - t_hi.min(axis=1)
    o["arr_rate"] = np.power(2.0, (o["tmax"] - T_REFERENCE) / T_DOUBLING)

    # ---- imbalance (unchanged) ----
    o["soc_spread"] = soc.max(axis=1) - soc.min(axis=1)

    # ---- NEW: within-vehicle pack identity, not just fleet-relative spread ----
    # soc_spread (above) is magnitude only -- it can't tell "pack C is always
    # the low one" from "a different pack drifts low every day". Each pack's
    # signed deviation from THIS vehicle's own 3-pack mean is self-referencing
    # (three packs on one bus share ambient and duty cycle, so this needs no
    # fleet-percentile normalisation) and preserves which pack, not just how far.
    soc_row_mean = soc.mean(axis=1)
    for p in PACKS:
        o[f"soc_dev_{p}"] = df[f"{p}_battery_pack_soc"] - soc_row_mean
    o["cell_delta"] = _nanmax_rows(np.column_stack(
        [df[f"{p}_max_cell_volt"].to_numpy() - df[f"{p}_min_cell_volt"].to_numpy()
         for p in PACKS]))
    o["soh_min"] = soh.min(axis=1)

    # ---- electrical ----
    o["cur_total"] = cur.sum(axis=1, min_count=1)
    o["cur_abs"] = o["cur_total"].abs()
    o["under_load"] = (o["cur_abs"] > LOAD_AMPS).astype(float)

    # ---- NEW: cooling circuit ----
    # delta-T is only physically meaningful while heat is being generated.
    dts = np.column_stack([df[f"{p}_coolant_temp_out"].to_numpy()
                           - df[f"{p}_coolant_temp_in"].to_numpy() for p in PACKS])
    o["coolant_dt"] = np.nanmean(np.where(np.isnan(dts), np.nan, dts), axis=1)
    o["coolant_dt_worst"] = np.nanmin(np.where(np.isnan(dts), np.inf, dts), axis=1)
    o["coolant_dt_worst"] = o["coolant_dt_worst"].replace(np.inf, np.nan)
    o["coolant_in"] = df[[f"{p}_coolant_temp_in" for p in PACKS]].mean(axis=1)
    o["coolant_out"] = df[[f"{p}_coolant_temp_out" for p in PACKS]].mean(axis=1)
    # heat rejected per amp -- collapses when the pump or BCS gas fails
    o["dt_per_amp"] = np.where(o["cur_abs"] > LOAD_AMPS,
                               o["coolant_dt"] / o["cur_abs"], np.nan)
    # pack temp above coolant inlet: how hard the pack is fighting its cooling
    o["pack_over_coolant"] = o["tmax"] - o["coolant_in"]

    # ---- NEW: contactors / HVIL ----
    con = df[[f"{p}_main_contactors_status" for p in PACKS]]
    o["contactor_open"] = (con.min(axis=1) == 0).astype(float)

    # ---- NEW: insulation ----
    # 1200 is a SENTINEL, not a reading. Cross-tab against contactor status:
    #   contactors open   -> insulation = 1200 at every quartile (pack isolated)
    #   contactors closed -> median 88, IQR 86..122  (the real measurement)
    # So insulation is only meaningful while the pack is connected. An earlier
    # "<100" threshold flagged 62.7% of samples -- it was detecting "contactors
    # closed", not a fault. Real faults sit below the ~85 normal band: 0.13% of
    # samples fall under 80, 0.02% under 60.
    ins = df[[f"{p}_insulation_value" for p in PACKS]].copy()
    ins = ins.mask(ins >= 1200)                      # drop the isolated-pack sentinel
    ins = ins.mask(con.to_numpy() == 0)              # and anything while disconnected
    o["insulation_min"] = ins.min(axis=1)
    o["insulation_low"] = (o["insulation_min"] < 60).astype(float)
    o["hvil_fault"] = (df["hvil_monitoring_status"] == 0).astype(float) \
        if "hvil_monitoring_status" in df.columns else 0.0

    # ---- state flags ----
    o["charging"] = ((df["charging_status_1"] == 1) | (df["charging_status_2"] == 1)).astype(float)
    o["resting"] = (o["cur_abs"] < 2).astype(float)
    o["charge_current"] = df[["charging_current_1", "charging_current_2"]].max(axis=1) \
        if "charging_current_1" in df.columns else np.nan

    # ---- exposure indicators ----
    o["exc_t41"] = (o["tmax"] > T_THRESHOLD).astype(float)
    o["exc_t45"] = (o["tmax"] > 45).astype(float)
    o["exc_cd05"] = (o["cell_delta"] > CELL_DELTA_THRESHOLD).astype(float)
    o["exc_soc10"] = (o["soc_spread"] > SOC_SPREAD_THRESHOLD).astype(float)
    # cooling stress: under load yet rejecting no heat
    o["exc_nocool"] = ((o["under_load"] == 1) & (o["coolant_dt"] <= 0)).astype(float)

    ah = o["cur_total"] * o["dt"] / 3600.0
    o["ah_charged"] = ah.clip(lower=0)
    o["ah_discharged"] = (-ah).clip(lower=0)
    return o


def _aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    minutes = rows["dt"] / 60.0
    g = rows.groupby(["veh", "day"])

    w = pd.DataFrame({
        "veh": rows.veh, "day": rows.day, "seconds": rows.dt,
        "min_t41": rows.exc_t41 * minutes,
        "min_t45": rows.exc_t45 * minutes,
        "min_cd05": rows.exc_cd05 * minutes,
        "min_soc10": rows.exc_soc10 * minutes,
        "min_nocool": rows.exc_nocool * minutes,
        "min_charging": rows.charging * minutes,
        "min_resting": rows.resting * minutes,
        "min_load": rows.under_load * minutes,
        "min_contactor_open": rows.contactor_open * minutes,
        "min_insulation_low": rows.insulation_low * minutes,
        "arr_dose": rows.arr_rate * minutes,
        "ah_charged": rows.ah_charged,
        "ah_discharged": rows.ah_discharged,
        "n_hvil_fault": rows.hvil_fault,
    }).groupby(["veh", "day"]).sum()
    w["hours_logged"] = w.pop("seconds") / 3600.0

    qcols = ["tmax", "tgrad", "tpack_spread", "soc_spread", "cell_delta", "soh_min",
             "coolant_dt", "coolant_dt_worst", "coolant_in", "coolant_out",
             "dt_per_amp", "pack_over_coolant", "insulation_min", "cur_abs"]
    q05 = g[qcols].quantile(0.05)
    q50 = g[qcols].quantile(0.50)
    q95 = g[qcols].quantile(0.95)
    q99 = g[["tmax"]].quantile(0.99)

    lv = pd.DataFrame({
        "n_samples": g.size(),
        "tmax_p95": q95.tmax, "tmax_p99": q99.tmax,
        "tgrad_p95": q95.tgrad, "tpack_spread_p95": q95.tpack_spread,
        "soc_spread_p95": q95.soc_spread, "cell_delta_p95": q95.cell_delta,
        "soh_min": q05.soh_min,
        # cooling: the MEDIAN matters more than extremes here, because delta-T is
        # quantised to 1 C and a single sample carries almost no information
        "coolant_dt_p50": q50.coolant_dt,
        "coolant_dt_p05": q05.coolant_dt,
        "coolant_dt_worst_p05": q05.coolant_dt_worst,
        "coolant_in_p50": q50.coolant_in,
        "coolant_out_p95": q95.coolant_out,
        "dt_per_amp_p50": q50.dt_per_amp,
        "pack_over_coolant_p95": q95.pack_over_coolant,
        "insulation_min_p05": q05.insulation_min,
        "cur_abs_p95": q95.cur_abs,
    })

    day = w.join(lv)
    # mean delta-T while genuinely under load -- the headline cooling metric
    ul = rows[rows.under_load == 1]
    if len(ul):
        day = day.join(ul.groupby(["veh", "day"]).coolant_dt.mean()
                         .rename("coolant_dt_underload"))
    else:
        day["coolant_dt_underload"] = np.nan

    # per-pack mean SOC deviation from this vehicle's own 3-pack mean, per day
    dev_cols = [f"soc_dev_{p}" for p in PACKS]
    day = day.join(g[dev_cols].mean().add_suffix("_mean"))

    return day.reset_index()


def build_day(args) -> pd.DataFrame | None:
    date, keys = args
    cache = os.path.join(CACHE_DIR, f"{date}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    try:
        raw = _read_day(keys)
        if raw is None or raw.empty:
            return None
        clean = _clean(raw)
        if clean.empty:
            return None
        out = _aggregate(_derive(clean))
        out.to_parquet(cache, index=False)
        return out
    except Exception as exc:                                  # noqa: BLE001
        print(f"[warn] {date}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-days", type=int, default=None, help="smoke test on N days")
    ap.add_argument("--out", default=OUTPUT)
    args = ap.parse_args()

    if not os.path.exists(INVENTORY):
        sys.exit(f"{INVENTORY} not found -- run `python s3_ingest.py` first")
    os.makedirs(CACHE_DIR, exist_ok=True)

    inv = pd.read_csv(INVENTORY)
    inv["event_date"] = inv.key.str.extract(r"event_date=(\d{4}-\d{2}-\d{2})")
    groups = [(d, g.key.tolist()) for d, g in inv.groupby("event_date")]
    if args.limit_days:
        groups = groups[:args.limit_days]

    print(f"building {len(groups)} day-partitions "
          f"({inv['size'].sum()/1e9:.2f} GB) with {args.workers} workers")

    done = 0
    parts = []
    with ProcessPoolExecutor(args.workers) as pool:
        for res in pool.map(build_day, groups):
            done += 1
            if res is not None:
                parts.append(res)
            if done % 20 == 0:
                print(f"  {done}/{len(groups)} days", flush=True)

    if not parts:
        sys.exit("no data produced")

    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.to_datetime(df["day"])
    df = df.sort_values(["veh", "day"]).reset_index(drop=True)

    hours = df.hours_logged.replace(0, np.nan)
    for c in ("min_t41", "min_t45", "min_cd05", "min_soc10", "min_nocool",
              "arr_dose", "min_contactor_open", "min_insulation_low"):
        df[f"{c}_rate"] = df[c] / hours
    df["ah_throughput"] = df.ah_charged + df.ah_discharged

    df.to_parquet(args.out, index=False)
    print(f"\nvehicle-days : {len(df):,}")
    print(f"vehicles     : {df.veh.nunique()}")
    print(f"range        : {df.day.min().date()} -> {df.day.max().date()}")
    print(f"columns      : {len(df.columns)}")
    print(f"written      : {args.out}")


if __name__ == "__main__":
    main()
