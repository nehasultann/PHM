"""
DTC ingestion via the events-summary API -- the correct source, found late.

WHY THIS REPLACES dtc_extract.py / the raw /api/events endpoint
-----------------------------------------------------------------
The raw endpoint returns one row per individual fault occurrence, and a single
persistent fault re-fires every ~7 seconds. A day of real fleet activity is
tens of thousands of rows, at a measured ~10-12s per 300-row page (server-side
cost, not client pacing) -- pulling ~74 days exhaustively would take hours, and
every day we tried had to be time-boxed and reported as a partial sample.

/api/events-summary pre-aggregates server-side: one row per
(vehicle, dtc_code) combination within the requested window, with
first_occurrence/last_occurrence already collapsed. A full day is ~130-250
rows instead of tens of thousands, and request cost is a near-constant ~30s
REGARDLESS of window width (1 day, 4 days, and 3 weeks all measured ~30-31s;
a full ~2.5-month single request timed out at 90s, so there is a limit, but it
is not proportional to range in the way the raw endpoint's page count is).

GRANULARITY CAVEAT -- read before trusting a "duration"
---------------------------------------------------------
first_occurrence/last_occurrence are the min/max timestamp of ALL matching
events **within the requested window**. If a fault fires, clears, and fires
again three separate times inside one chunk, this endpoint reports ONE row
spanning the earliest to the latest -- it does not itself distinguish separate
episodes. Chunk width is therefore a real methodological choice, not just a
performance knob: WIDER chunks under-count distinct episodes and overstate
individual episode duration. This module chunks at 20 days as a cost/
granularity compromise; a duration-sensitive analysis should re-pull at
daily granularity for the specific vehicles/codes of interest.

    python dtc_summary.py --start 2026-05-30 --end 2026-08-11
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd
import requests

import paths

BASE_URL = "https://webhooks.transvolt.org/api/events-summary"
CHUNK_DAYS = 20
MAX_RETRIES = 4
BACKOFF_SECONDS = 3.0
REQUEST_TIMEOUT = 60

log = logging.getLogger("dtc_summary")


def _token() -> str:
    import os
    tok = os.environ.get("TRANSVOLT_WEBHOOK_TOKEN")
    if not tok:
        sys.exit("TRANSVOLT_WEBHOOK_TOKEN is not set.\n  export TRANSVOLT_WEBHOOK_TOKEN=...")
    return tok


def fetch_chunk(start: str, end: str, vendor: str, spv: str,
                session: requests.Session) -> list[dict]:
    """One chunk, following cursor pagination defensively (not yet observed
    to trigger at the chunk sizes used here, but the API supports it)."""
    params = {"vendor": vendor, "spv": spv, "start_date": start, "end_date": end}
    rows: list[dict] = []

    while True:
        payload = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                r = session.get(BASE_URL, params=params, timeout=REQUEST_TIMEOUT)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.exceptions.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                payload = r.json()
                break
            except (requests.exceptions.RequestException, ValueError) as exc:
                if attempt == MAX_RETRIES:
                    log.warning("  %s..%s failed after %d retries: %s", start, end,
                               MAX_RETRIES, exc)
                    return rows
                sleep = BACKOFF_SECONDS * (2 ** (attempt - 1))
                log.warning("  retry %d/%d in %.0fs (%s)", attempt, MAX_RETRIES, sleep, exc)
                time.sleep(sleep)

        rows.extend(payload.get("results", []))
        if not payload.get("has_next"):
            return rows
        cursor = payload.get("next_cursor")
        if not cursor:
            return rows
        params["cursor"] = cursor


def chunk_bounds(start: str, end: str, chunk_days: int) -> pd.DatetimeIndex:
    """Half-open chunk boundaries covering [start, end] INCLUSIVE.

    Each chunk runs bounds[i] .. bounds[i+1] - 1 day, so a boundary strictly
    after `end` must always exist or the final period is silently dropped.

    That is not hypothetical -- the original guard tested `bounds[-1] < end`,
    which holds for CHUNK_DAYS=20 (date_range lands on 07-29, short of an 08-11
    end, so the sentinel gets appended) but fails for chunk_days=1, where
    date_range lands exactly ON 08-11 and no sentinel is added. Daily pulls
    therefore lost their last day. `<=` covers both: append whenever the last
    boundary does not already sit past `end`.
    """
    bounds = pd.date_range(start, end, freq=f"{chunk_days}D")
    if bounds.empty or bounds[-1] <= pd.Timestamp(end):
        bounds = bounds.append(pd.DatetimeIndex([pd.Timestamp(end) + pd.Timedelta(days=1)]))
    return bounds


def ingest(start: str, end: str, vendor: str = "eka", spv: str = "NAGPUR",
          chunk_days: int = CHUNK_DAYS) -> pd.DataFrame:
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {_token()}", "Accept": "application/json"})

    bounds = chunk_bounds(start, end, chunk_days)

    frames = []
    for i in range(len(bounds) - 1):
        c_start = bounds[i].strftime("%Y-%m-%d")
        c_end = (bounds[i + 1] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        t0 = time.monotonic()
        rows = fetch_chunk(c_start, c_end, vendor, spv, session)
        log.info("%s -> %s : %4d rows  (%.0fs)", c_start, c_end, len(rows),
                 time.monotonic() - t0)
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        sys.exit("No records returned for any chunk in the requested range.")

    df = pd.concat(frames, ignore_index=True)
    df["first_occurrence"] = pd.to_datetime(df["first_occurrence"], format="ISO8601")
    df["last_occurrence"] = pd.to_datetime(df["last_occurrence"], format="ISO8601")
    df["day"] = df["first_occurrence"].dt.tz_localize(None).dt.normalize()

    before = len(df)
    key = ["vehicle_number", "dtc_code", "first_occurrence", "last_occurrence"]
    df = df.drop_duplicates(subset=[c for c in key if c in df.columns])
    log.info("deduplicated %d -> %d rows", before, len(df))
    return df


def summarise(df: pd.DataFrame) -> None:
    print(f"\nrows: {len(df):,}  vehicles: {df.vehicle_number.nunique()}  "
          f"window: {df.first_occurrence.min()} -> {df.last_occurrence.max()}")

    print("\n=== BY SYSTEM ===")
    print(df.groupby("system").agg(
        rows=("dtc_code", "size"), vehicles=("vehicle_number", "nunique")
    ).sort_values("rows", ascending=False).to_string())

    print("\n=== BY DTC CODE ===")
    print(df.groupby(["dtc_code", "description", "system", "subsystem", "severity"]).agg(
        rows=("vehicle_number", "size"), vehicles=("vehicle_number", "nunique")
    ).sort_values("rows", ascending=False).to_string())

    print("\n=== BY SEVERITY ===")
    print(df.groupby("severity").agg(
        rows=("dtc_code", "size"), vehicles=("vehicle_number", "nunique")
    ).sort_values("rows", ascending=False).to_string())

    print("\n=== TOP 15 VEHICLES BY DISTINCT-FAULT ROW COUNT ===")
    print(df.groupby("vehicle_number").size().sort_values(ascending=False).head(15).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-05-30")
    ap.add_argument("--end", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    ap.add_argument("--vendor", default="eka")
    ap.add_argument("--spv", default="NAGPUR")
    ap.add_argument("--chunk-days", type=int, default=CHUNK_DAYS)
    ap.add_argument("--out", default=str(paths.DATA_PROCESSED / "dtc_summary.csv"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")

    df = ingest(args.start, args.end, args.vendor, args.spv, args.chunk_days)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nwrote {args.out}  ({len(df):,} rows)")
    summarise(df)


if __name__ == "__main__":
    main()
