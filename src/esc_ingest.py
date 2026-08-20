"""
Ingest voltrack_jobs.esc -- daily energy / distance / efficiency per vehicle.

    s3://tmpl-voltrack-jobs/warehouse/esc/spv=<SPV>/...

Per direction: energy comes from this table, NOT from silver/round_trip_efficiency
(whose charge/discharge cycle calculations are incomplete -- most rows carry
rte_status='NO_NEXT_CHARGE' and null efficiency).

esc already carries distance_km with a distance_source flag, so silver/daily_distance
is only needed where esc's distance is missing or haversine-derived.

Columns of interest:
    energy_stored_kwh, energy_consumed_kwh   -- daily energy in / out
    distance_km, distance_source             -- odometer or calculated
    efficiency_consumed_kwh_per_km           -- THE degradation indicator
    battery_capacity_kwh, soh
    is_outlier, outlier_reasons              -- upstream QC, respect it
"""

from __future__ import annotations

import io
import sys
from concurrent.futures import ThreadPoolExecutor

import boto3
import pandas as pd

import paths

BUCKET = "tmpl-voltrack-jobs"
PREFIX = "warehouse/esc/"
DIST_BUCKET = "tmpl-voltrack-jobs"
DIST_PREFIX = "silver/daily_distance/"
OUT = paths.DATA_PROCESSED / "esc_daily.parquet"

s3 = boto3.client("s3", region_name="ap-south-1")


def _parse(b: bytes):
    if b[:4] == b"PAR1":
        return pd.read_parquet(io.BytesIO(b))
    if b[:2] == b"\x1f\x8b":
        import gzip
        return _parse(gzip.decompress(b))
    if b[:1] in (b"{", b"["):
        return pd.read_json(io.BytesIO(b), lines=b"\n{" in b[:4096])
    try:
        return pd.read_csv(io.BytesIO(b))
    except Exception:
        return None


def list_keys(bucket: str, prefix: str) -> list[str]:
    keys, tok = [], None
    while True:
        kw = dict(Bucket=bucket, Prefix=prefix, MaxKeys=1000)
        if tok:
            kw["ContinuationToken"] = tok
        r = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in r.get("Contents", []) if o["Size"] > 500]
        if not r.get("IsTruncated"):
            return keys
        tok = r["NextContinuationToken"]


def load(bucket: str, keys: list[str], workers: int = 16) -> pd.DataFrame:
    def one(k):
        try:
            d = _parse(s3.get_object(Bucket=bucket, Key=k)["Body"].read())
            if d is not None and not d.empty:
                # spv is a hive partition key, absent from the file body
                for seg in k.split("/"):
                    if seg.startswith("spv="):
                        d["_spv_part"] = seg.split("=", 1)[1]
                return d
        except Exception as exc:
            print(f"  [warn] {k}: {type(exc).__name__}", file=sys.stderr)
        return None

    with ThreadPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(one, keys) if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    keys = list_keys(BUCKET, PREFIX)
    print(f"esc objects: {len(keys):,}")
    esc = load(BUCKET, keys)
    if esc.empty:
        sys.exit("no esc data")

    esc["date"] = pd.to_datetime(esc["date"])
    esc = esc.rename(columns={"registration_number": "veh", "date": "day"})
    esc = esc.drop_duplicates(["veh", "day"], keep="last")

    print(f"rows {len(esc):,} | vehicles {esc.veh.nunique()} | "
          f"{esc.day.min().date()} -> {esc.day.max().date()}")
    print(f"spv mix: {esc.spv.value_counts().to_dict()}")

    nag = esc[esc.spv.eq("NAGPUR")].copy()
    print(f"\nNAGPUR: {len(nag):,} rows, {nag.veh.nunique()} vehicles, "
          f"{nag.day.min().date()} -> {nag.day.max().date()}")
    print(f"  days covered: {nag.day.nunique()}")
    print(f"  distance_source: {nag.distance_source.value_counts().to_dict()}")
    print(f"  is_outlier: {nag.is_outlier.mean()*100:.1f}%")
    print(f"  outlier reasons: {nag[nag.is_outlier].outlier_reasons.value_counts().head(6).to_dict()}")

    print("\n  efficiency_consumed_kwh_per_km (clean rows only):")
    clean = nag[~nag.is_outlier]
    print(clean.efficiency_consumed_kwh_per_km.describe(
        percentiles=[.05, .5, .95]).round(3).to_string())
    print(f"\n  energy_consumed_kwh : median {clean.energy_consumed_kwh.median():.1f}")
    print(f"  distance_km         : median {clean.distance_km.median():.1f}")
    print(f"  battery_capacity_kwh: {nag.battery_capacity_kwh.value_counts().to_dict()}")
    print(f"  soh                 : median {nag.soh.median():.2f}  "
          f"range [{nag.soh.min():.1f}, {nag.soh.max():.1f}]")

    nag.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
