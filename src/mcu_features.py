"""
Vehicle-day feature builder for MCU (motor controller) telemetry.

Source: s3://tmpl-telemetry-warehouse/warehouse/unified.db/mcu_raw_parsed/data/
        event_datetime=*/vendor=eka/spv=NAGPUR/  -- 195 objects, 1.42 GB,
        2026-02-09 -> 2026-08-23. Restricted deliberately: this bucket also
        holds intangles/ULTRATECH and eka/MBMT+UMT -- other customers' fleets
        sharing the same warehouse. Nothing outside vendor=eka/spv=NAGPUR is
        ever listed, downloaded, or read by this module.

WHY THIS EXISTS
---------------
Every model in this project up to now saw the battery pack only. But
90.91 "Overheat machine" (system=MCU, subsystem=Motor) is 63% of every DTC
ever raised (7,722 of 12,251 rows in dtc_summary_daily.csv) -- the single
largest fault category in the fleet, and one dtc_forecast.py already found
unforecastable as a binary target precisely BECAUSE it is near-universal
(98%+ positive rate: nearly every vehicle eventually raises it, so "will it
occur" has no discriminative power). That is a statement about the LABEL, not
about whether the motor's condition is knowable. Raw motor telemetry -- speed,
controller temperature, winding temperature, instantaneous power -- lets the
severity/timing/precursor question be asked directly instead, the same way
thermal_residual.py asked a continuous question of the battery pack once a
binary ticket label ran out of signal.

SCHEMA (confirmed by sampling one real day, 2026-08-20, 239 vehicles,
2,129,481 rows)
----------------------------------------------------------------------
    registration_number, gps_time, event_datetime, vendor, spv, imei,
    motor_speed (int, signed -- negative values observed, likely reverse/
                 regen rotation, kept as-is, not clipped),
    mcu_temperature (int, C), motor_temperature (int, C),
    instantaneous_power (float, signed -- negative = regenerative braking)

SCHEMA CHANGED MID-RANGE -- instantaneous_power does not exist before
2026-08-04. Bisected directly against the source (2026-08-03: absent,
2026-08-04: present) -- confirmed, not inferred. Power/load/regen features are
therefore NaN for 2026-02-09 through 2026-08-03 (~175 of 195 days) and only
populated for the final ~20 days. Every consumer of power_abs_p95, min_load,
min_regen must treat their near-total NaN rate over most of the range as
"instrument not yet installed," not as "vehicle never under load."

Day-partitioned like eka_raw_parsed_bms (event_datetime, not registration_number),
so (vehicle, day) aggregation is exact within a day -- same guarantee
s3_features.py relies on.

AUDIT DECISIONS, carried over from s3_features.py / phm_features.py where the
same failure mode reappears here
-----------------------------------------------------------------------------
  * event_datetime is the day key, NOT gps_time. Confirmed corrupt again: a
    single 2026-08-20 partition contained gps_time values from 2026-04-16
    through 2026-08-20 -- the same class of clock corruption already
    documented for the BMS extract, just not yet audited for this source.
  * mcu_temperature / motor_temperature: exact zero is a SENTINEL, scrubbed to
    NaN. Only 1.1% of samples in the audited day, but 0 C for an operating
    motor or its controller in Nagpur (Feb-Aug, no near-freezing days in the
    observation window) is a dropout, not a reading -- the same logic
    s3_features.py applies to pack temperature.
  * motor_speed / instantaneous_power: zero is NOT scrubbed. 41.9% of
    motor_speed samples and 9.0% of instantaneous_power samples are exactly
    zero -- a bus idling, coasting, or parked, exactly as current's zero-frac
    is genuine rest for the battery pack. Scrubbing it would erase every idle
    period from the duty-cycle features.
  * Percentiles, never max -- same one-dropout-row failure mode
    phm_features.py already documented for the BMS extract applies here.
  * Arrhenius-weighted thermal dose is computed for BOTH motor winding and
    controller temperature, using the SAME T_REFERENCE/T_DOUBLING constants
    s3_features.py uses for the battery pack. This is not an arbitrary reuse:
    Arrhenius-type acceleration of insulation and power-semiconductor
    degradation with temperature is standard reliability-engineering practice
    for motors and their controllers, not something borrowed loosely from a
    battery-specific model.

    python mcu_features.py --workers 8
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
from botocore.exceptions import ClientError, NoCredentialsError

import paths

BUCKET = "tmpl-telemetry-warehouse"
PREFIX = "warehouse/unified.db/mcu_raw_parsed/data/"
VENDOR, SPV = "eka", "NAGPUR"      # the ONLY partition this module ever touches
REGION = "ap-south-1"

CACHE_DIR = paths.DATA_CACHE / "mcu_daily_cache"
OUTPUT = paths.DATA_PROCESSED / "mcu_daily_features.parquet"

READ_COLUMNS = ["registration_number", "gps_time", "event_datetime",
                "motor_speed", "mcu_temperature", "motor_temperature",
                "instantaneous_power"]

SAMPLE_SECONDS = 5.0
MAX_GAP_SECONDS = 60.0
T_REFERENCE, T_DOUBLING = 30.0, 10.0     # same Arrhenius constants as s3_features.py
MOTOR_OVERHEAT_C = 120.0                 # exposure threshold -- see docstring caveat below
MCU_OVERHEAT_C = 80.0
LOAD_POWER_KW = 5.0                      # |power| above which the vehicle is "under load"

TS_MIN = pd.Timestamp("2025-01-01").timestamp()
TS_MAX = pd.Timestamp("2027-01-01").timestamp()

# EXPOSURE THRESHOLDS ARE PLACEHOLDERS, NOT CALIBRATED.
# T_THRESHOLD=41C for the battery pack came from the auto-generated ticket
# text ("SEVERE, above threshold") -- a real, documented operational limit.
# No equivalent ticket-derived limit exists yet for motor/MCU temperature, so
# MOTOR_OVERHEAT_C and MCU_OVERHEAT_C are round numbers chosen to be clearly
# inside the observed range, not validated limits. Treat min_motor_hot /
# min_mcu_hot as exploratory until cross-checked against 90.91's actual
# first_occurrence temperatures (see dtc_precursor.py).


def client():
    s3 = boto3.client("s3", region_name=REGION)
    try:
        boto3.client("sts", region_name=REGION).get_caller_identity()
    except NoCredentialsError:
        sys.exit("No AWS credentials found. Run `aws configure` (region ap-south-1) first.")
    except ClientError as e:
        print(f"[warn] sts denied ({e.response['Error']['Code']}) -- continuing", file=sys.stderr)
    return s3


def list_eka_nagpur_days() -> dict[str, list[str]]:
    """(event_datetime -> [keys]) for vendor=eka/spv=NAGPUR ONLY.

    Lists under the full data/ prefix and filters client-side rather than
    querying per-day, because the whole eka/NAGPUR partition is 195 objects --
    one list_objects_v2 page. This must never be swapped for an unfiltered
    listing: the same bucket holds intangles/ULTRATECH and eka/MBMT+UMT.
    """
    s3 = client()
    token = None
    by_day: dict[str, list[str]] = {}
    n_total, n_kept = 0, 0
    while True:
        kw = dict(Bucket=BUCKET, Prefix=PREFIX, MaxKeys=1000)
        if token:
            kw["ContinuationToken"] = token
        try:
            r = s3.list_objects_v2(**kw)
        except ClientError as e:
            err = e.response["Error"]
            sys.exit(f"list_objects_v2 denied: {err['Code']} -- {err.get('Message', '')}")
        for o in r.get("Contents", []):
            n_total += 1
            key = o["Key"]
            if f"/vendor={VENDOR}/spv={SPV}/" not in key:
                continue
            n_kept += 1
            day = key.split("event_datetime=")[1].split("/")[0]
            by_day.setdefault(day, []).append(key)
        if not r.get("IsTruncated"):
            break
        token = r.get("NextContinuationToken")
    print(f"listed {n_total} objects fleet-wide across all customers; "
         f"{n_kept} belong to vendor={VENDOR}/spv={SPV} across {len(by_day)} days")
    return by_day


def _read_day(keys: list[str]) -> pd.DataFrame | None:
    s3 = boto3.client("s3", region_name=REGION)
    frames = []
    for k in keys:
        body = s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()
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
    for c in ("mcu_temperature", "motor_temperature"):
        df.loc[df[c] == 0, c] = np.nan
    df["dt"] = (df.groupby("registration_number").ts.diff()
                  .clip(lower=0, upper=MAX_GAP_SECONDS).fillna(SAMPLE_SECONDS))
    return df


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame(index=df.index)
    o["veh"] = df["registration_number"]
    o["day"] = df["event_datetime"]
    o["dt"] = df["dt"]

    o["motor_speed"] = df["motor_speed"]
    o["motor_temp"] = df["motor_temperature"]
    o["mcu_temp"] = df["mcu_temperature"]
    # instantaneous_power does not exist before 2026-08-04 (confirmed by
    # bisection against the source, see module docstring) -- absent entirely
    # for ~175 of 195 days, not merely sparse.
    o["power"] = df["instantaneous_power"] if "instantaneous_power" in df.columns else np.nan
    o["power_abs"] = o["power"].abs()

    # Arrhenius-weighted thermal dose -- same construction as the battery pack
    # (s3_features.py), applied to winding and controller temperature.
    o["motor_arr_rate"] = np.power(2.0, (o["motor_temp"] - T_REFERENCE) / T_DOUBLING)
    o["mcu_arr_rate"] = np.power(2.0, (o["mcu_temp"] - T_REFERENCE) / T_DOUBLING)

    # `(NaN > x)` is False, not NaN -- comparing directly would silently read
    # every pre-2026-08-04 sample as "not under load" instead of "unmeasured".
    # Route through .where() so a missing power reading stays missing.
    o["under_load"] = (o["power_abs"] > LOAD_POWER_KW).where(o["power_abs"].notna()).astype(float)
    o["regen"] = (o["power"] < 0).where(o["power"].notna()).astype(float)
    o["idle"] = (o["motor_speed"] == 0).astype(float)

    o["exc_motor_hot"] = (o["motor_temp"] > MOTOR_OVERHEAT_C).astype(float)
    o["exc_mcu_hot"] = (o["mcu_temp"] > MCU_OVERHEAT_C).astype(float)
    return o


def _aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    minutes = rows["dt"] / 60.0
    g = rows.groupby(["veh", "day"])

    w = pd.DataFrame({
        "veh": rows.veh, "day": rows.day, "seconds": rows.dt,
        "min_motor_hot": rows.exc_motor_hot * minutes,
        "min_mcu_hot": rows.exc_mcu_hot * minutes,
        "min_load": rows.under_load * minutes,
        "min_regen": rows.regen * minutes,
        "min_idle": rows.idle * minutes,
        "motor_arr_dose": rows.motor_arr_rate * minutes,
        "mcu_arr_dose": rows.mcu_arr_rate * minutes,
    # min_count=1: an all-NaN group (a whole day with no power reading, before
    # 2026-08-04) must sum to NaN, not 0 -- plain .sum() defaults to skipna and
    # would silently report "zero minutes under load" for a day that was never
    # measured at all, indistinguishable from a day the vehicle genuinely idled.
    }).groupby(["veh", "day"]).sum(min_count=1)
    w["hours_logged"] = w.pop("seconds") / 3600.0

    qcols = ["motor_temp", "mcu_temp", "motor_speed", "power_abs"]
    q50 = g[qcols].quantile(0.50)
    q95 = g[qcols].quantile(0.95)
    q99 = g[["motor_temp", "mcu_temp"]].quantile(0.99)

    lv = pd.DataFrame({
        "n_samples": g.size(),
        "motor_temp_p50": q50.motor_temp, "motor_temp_p95": q95.motor_temp,
        "motor_temp_p99": q99.motor_temp,
        "mcu_temp_p50": q50.mcu_temp, "mcu_temp_p95": q95.mcu_temp,
        "mcu_temp_p99": q99.mcu_temp,
        "motor_speed_p95": q95.motor_speed,
        "power_abs_p95": q95.power_abs,
    })

    day = w.join(lv)
    return day.reset_index()


# candidates for the leak-free forecast window (dtc_forecast.py, §9A). Deliberately
# excludes power_abs_p95, min_load, min_regen, min_idle -- the power sensor
# doesn't exist before 2026-08-04, and every forecast feature window in this
# project ends 2026-05-29 (strictly pre-DTC-data), so those columns are 100%
# NaN over the whole window. Confirmed, not assumed: checked directly before
# writing this list.
CURATED = [
    "motor_temp_p50", "motor_temp_p95", "motor_temp_p99",
    "mcu_temp_p50", "mcu_temp_p95", "mcu_temp_p99",
    "motor_speed_p95", "motor_arr_dose_rate", "mcu_arr_dose_rate",
    "min_motor_hot_rate", "min_mcu_hot_rate",
]


def vehicle_features(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Collapse the MCU feature period to one row per vehicle, same shape as
    vehicle_risk.vehicle_features so the two merge cleanly on `veh`."""
    w = df[(df.day >= start) & (df.day <= end)].copy()
    cols = [c for c in CURATED if c in w.columns]
    g = w.groupby("veh")
    out = g[cols].mean().add_prefix("mcu_").add_suffix("_mean")
    out = out.join(g[cols].quantile(0.95).add_prefix("mcu_").add_suffix("_p95"))
    out["mcu_days_observed"] = g.size()
    return out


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
    ap.add_argument("--out", default=str(OUTPUT))
    args = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)

    by_day = list_eka_nagpur_days()
    groups = sorted(by_day.items())
    if args.limit_days:
        groups = groups[:args.limit_days]

    print(f"building {len(groups)} day-partitions with {args.workers} workers")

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
    for c in ("min_motor_hot", "min_mcu_hot", "min_load", "min_regen",
              "motor_arr_dose", "mcu_arr_dose"):
        df[f"{c}_rate"] = df[c] / hours

    df.to_parquet(args.out, index=False)
    print(f"\nvehicle-days : {len(df):,}")
    print(f"vehicles     : {df.veh.nunique()}")
    print(f"range        : {df.day.min().date()} -> {df.day.max().date()}")
    print(f"columns      : {len(df.columns)}")
    print(f"written      : {args.out}")


if __name__ == "__main__":
    main()
