"""
DTC / event extraction from the Transvolt webhook API.

Replaces dtc_script.py, which silently under-fetched: it requested
2026-03-01 -> 2026-08-01 (five months) and returned 5,100 records spanning
5.2 hours (2026-08-01 23:55 -> 2026-08-02 05:07), then logged
"PROCESS COMPLETED SUCCESSFULLY".

Two symptoms pointed at an API-contract mismatch rather than a logic bug:
  * the returned data EXCEEDED the requested end_date, so the date filter was
    not being applied the way the caller assumed;
  * collection stopped at exactly 5,100 records, newest-first -- consistent
    with a server-side result cap or has_next going false early.

Fixes here:
  1. Chunk the range by day and fetch each day independently, so one capped
     response cannot truncate the whole extraction.
  2. Verify coverage after the fact and FAIL LOUDLY on short days, instead of
     reporting success.
  3. Read the token from the environment. The previous version hardcoded a live
     bearer token in a OneDrive-synced folder.
  4. Checkpoint per day so a long run can resume instead of restarting.
  5. Deduplicate on event id -- day boundaries and cursor replay both produce
     overlaps.

Usage:
    export TRANSVOLT_WEBHOOK_TOKEN=...        # never inline the token
    python dtc_extract.py --start 2026-02-01 --end 2026-08-10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = os.environ.get("TRANSVOLT_EVENTS_URL", "https://webhooks.transvolt.org/api/events")
CHECKPOINT_DIR = Path("dtc_cache")
OUTPUT_FILE = "eka_nagpur_events_full.csv"

MAX_RETRIES = 4
BACKOFF_SECONDS = 2.0
PAGE_PAUSE = 0.2
PAGE_LIMIT = 500          # hard safety valve: pages per single day

# The server itself is the bottleneck: ~10-12s per page regardless of payload,
# not our pacing. A single chatty day (one fault re-firing every ~7s for hours)
# can run past 100 pages = ~20 minutes. MAX_SECONDS_PER_DAY bounds cost
# predictably; PAGE_LIMIT is only a backstop. When a day is cut short by the
# time budget, verify() and the per-day summary both say so explicitly -- this
# is a documented SAMPLE of that day's faults, not an exhaustive count, and
# must never be reported as one.
MAX_SECONDS_PER_DAY = 90

log = logging.getLogger("dtc")


def _token() -> str:
    tok = os.environ.get("TRANSVOLT_WEBHOOK_TOKEN")
    if not tok:
        sys.exit(
            "TRANSVOLT_WEBHOOK_TOKEN is not set.\n"
            "  export TRANSVOLT_WEBHOOK_TOKEN=...   (do not hardcode it)"
        )
    return tok


def fetch_day(day: pd.Timestamp, vendor: str, spv: str, session: requests.Session,
             max_seconds: float = MAX_SECONDS_PER_DAY) -> tuple[list[dict], bool]:
    """Every event for a single day, following cursor pagination.

    Returns (rows, truncated). truncated=True means the time or page budget
    ran out before has_next went false -- this is then a SAMPLE of the day,
    not the full count, and callers must say so.
    """
    params = {
        "vendor": vendor,
        "spv": spv,
        "start_date": day.strftime("%Y-%m-%d"),
        "end_date": (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    rows: list[dict] = []
    page = 0
    t0 = time.monotonic()

    while page < PAGE_LIMIT:
        if time.monotonic() - t0 > max_seconds:
            log.info("  %s: time budget (%.0fs) reached after %d pages, %d rows -- sampled",
                     day.date(), max_seconds, page, len(rows))
            return rows, True

        page += 1
        payload = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = session.get(BASE_URL, params=params, timeout=30)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.exceptions.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                payload = resp.json()
                break
            except (requests.exceptions.RequestException, ValueError) as exc:
                if attempt == MAX_RETRIES:
                    log.warning("  %s page %d failed after %d retries: %s -- stopping day",
                               day.date(), page, MAX_RETRIES, exc)
                    return rows, True
                sleep = BACKOFF_SECONDS * (2 ** (attempt - 1))
                log.warning("  retry %d/%d in %.1fs (%s)", attempt, MAX_RETRIES, sleep, exc)
                time.sleep(sleep)

        batch = payload.get("results", [])
        rows.extend(batch)

        if not payload.get("has_next"):
            return rows, False
        cursor = payload.get("next_cursor")
        if not cursor:
            log.warning("  %s: has_next=True but no next_cursor -- stopping", day.date())
            return rows, True
        params["cursor"] = cursor
        time.sleep(PAGE_PAUSE)

    log.warning("  %s: hit PAGE_LIMIT=%d -- sampled", day.date(), PAGE_LIMIT)
    return rows, True


def extract(start: str, end: str, vendor: str, spv: str, refresh: bool,
           max_seconds_per_day: float = MAX_SECONDS_PER_DAY) -> tuple[pd.DataFrame, set[str]]:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    days = pd.date_range(start, end, freq="D")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {_token()}", "Accept": "application/json"})

    frames = []
    truncated_days: set[str] = set()
    for day in days:
        cache = CHECKPOINT_DIR / f"{day:%Y-%m-%d}.json"
        trunc_marker = CHECKPOINT_DIR / f"{day:%Y-%m-%d}.truncated"
        if cache.exists() and not refresh:
            rows = json.loads(cache.read_text(encoding="utf-8"))
            was_trunc = trunc_marker.exists()
            log.info("%s  %5d rows (cached%s)", day.date(), len(rows),
                    ", SAMPLED" if was_trunc else "")
        else:
            rows, was_trunc = fetch_day(day, vendor, spv, session, max_seconds_per_day)
            cache.write_text(json.dumps(rows), encoding="utf-8")
            if was_trunc:
                trunc_marker.write_text("1")
            elif trunc_marker.exists():
                trunc_marker.unlink()
            log.info("%s  %5d rows%s", day.date(), len(rows), "  SAMPLED" if was_trunc else "")
        if was_trunc:
            truncated_days.add(f"{day:%Y-%m-%d}")
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        sys.exit("No records returned for any day in the requested range.")

    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    if "id" in df.columns:
        df = df.drop_duplicates("id")
    log.info("deduplicated %d -> %d rows", before, len(df))
    return df, truncated_days


def verify(df: pd.DataFrame, start: str, end: str, truncated_days: set[str] | None = None) -> bool:
    """Report coverage honestly. The old script could not have caught this."""
    ts = pd.to_datetime(df["event_timestamp"], format="ISO8601", utc=True)
    got_lo, got_hi = ts.min(), ts.max()
    want_lo = pd.Timestamp(start, tz="UTC")
    want_hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)

    covered = set(ts.dt.tz_convert("Asia/Kolkata").dt.date)
    requested = set(pd.date_range(start, end, freq="D").date)
    missing = sorted(requested - covered)

    print("\n" + "=" * 62)
    print("COVERAGE CHECK")
    print("=" * 62)
    print(f"  requested : {start} -> {end}  ({len(requested)} days)")
    print(f"  returned  : {got_lo:%Y-%m-%d %H:%M} -> {got_hi:%Y-%m-%d %H:%M}")
    print(f"  days with data : {len(covered)} / {len(requested)}")
    print(f"  rows           : {len(df):,}")
    print(f"  vehicles       : {df['vehicle_number'].nunique()}")

    ok = True
    if got_lo > want_lo + pd.Timedelta(days=1):
        print(f"  !! start short by {(got_lo - want_lo).days} days")
        ok = False
    if got_hi < want_hi - pd.Timedelta(days=2):
        print(f"  !! end short by {(want_hi - got_hi).days} days")
        ok = False
    if missing:
        print(f"  !! {len(missing)} days returned nothing, e.g. {missing[:8]}")
        # empty days are legitimate (no faults); flag but do not fail on them alone
    if truncated_days:
        print(f"  !! {len(truncated_days)} days hit the time/page budget and are PARTIAL "
              f"SAMPLES, not exhaustive counts: {sorted(truncated_days)[:10]}"
              f"{' ...' if len(truncated_days) > 10 else ''}")
        ok = False
    print("  VERDICT   :", "coverage OK" if ok else "INCOMPLETE -- do not treat as a full history")
    return ok


def episodes(df: pd.DataFrame, debounce_minutes: int = 10) -> pd.DataFrame:
    """Collapse DTC chatter into fault episodes.

    A single fault re-fires roughly every 7 seconds; the Aug 1-2 sample held
    5,100 raw rows for 34 real episodes (~150 rows each). Any analysis on raw
    row counts measures chatter, not faults.
    """
    d = df.copy()
    d["ts"] = pd.to_datetime(d["event_timestamp"], format="ISO8601")
    d = d.sort_values(["vehicle_number", "dtc_code", "ts"])
    gap = d.groupby(["vehicle_number", "dtc_code"])["ts"].diff()
    d["_new"] = (gap.isna() | (gap > pd.Timedelta(minutes=debounce_minutes))).astype(int)
    d["episode"] = d.groupby(["vehicle_number", "dtc_code"])["_new"].cumsum()

    keys = ["vehicle_number", "dtc_code", "description", "system", "subsystem",
            "severity", "episode"]
    keys = [k for k in keys if k in d.columns]
    ep = d.groupby(keys).agg(n_raw=("ts", "size"), start=("ts", "min"),
                             end=("ts", "max")).reset_index()
    ep["duration_min"] = (ep["end"] - ep["start"]).dt.total_seconds() / 60
    return ep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-02-01")
    ap.add_argument("--end", default="2026-08-10")
    ap.add_argument("--vendor", default="eka")
    ap.add_argument("--spv", default="NAGPUR")
    ap.add_argument("--refresh", action="store_true", help="ignore per-day cache")
    ap.add_argument("--out", default=OUTPUT_FILE)
    ap.add_argument("--max-seconds-per-day", type=float, default=MAX_SECONDS_PER_DAY,
                    help="time budget per day; the API runs ~10-12s/page server-side, "
                         "so this bounds cost predictably on chatty days")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")

    df, truncated = extract(args.start, args.end, args.vendor, args.spv, args.refresh,
                            args.max_seconds_per_day)
    complete = verify(df, args.start, args.end, truncated)

    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nwrote {args.out}  ({len(df):,} raw events)")

    ep = episodes(df)
    ep_path = args.out.replace(".csv", "_episodes.csv")
    ep.to_csv(ep_path, index=False, encoding="utf-8-sig")
    print(f"wrote {ep_path}  ({len(ep):,} fault episodes, "
          f"{len(df)/max(len(ep),1):.0f} raw rows per episode)")

    if "system" in ep.columns:
        print("\nepisodes by system:")
        print(ep.groupby("system").agg(episodes=("episode", "size"),
                                       vehicles=("vehicle_number", "nunique")).to_string())

    sys.exit(0 if complete else 1)     # non-zero so a pipeline notices


if __name__ == "__main__":
    main()
