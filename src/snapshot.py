"""
Freeze predictions the day they are made, so they can be scored later.

THE PROBLEM THIS SOLVES
-----------------------
validate_predictions.py checks shipped forecasts against a newer DTC pull, and
its claim to be genuinely prospective rests on one thing: the predictions were
written before the newer data existed. But it reads them from outputs/19_ and
outputs/23_ -- files that every `python run_all.py` overwrites in place.

So the claim decays silently. Re-run dtc_survival.py after refreshing the DTC
log and outputs/19_ is now fitted on data that includes the very window it is
about to be "prospectively" scored against. Nothing errors. The concordance
just quietly becomes a backtest wearing a prospective label, and it is
unrecoverable after the fact because the original file is gone.

A frozen snapshot makes the claim structural instead of procedural. Once
written, predictions/<date>/ is never modified -- it is what we believed on
that date, and it stays that way whatever happens to outputs/ afterwards.

WHAT GETS FROZEN
----------------
The forward-looking artifacts only -- the ones that assert something about the
future and can therefore be right or wrong. Rankings of past exposure
(09_dtc_validation, 16_correlation_matrix) are descriptions of data already in
hand and are not scoreable in this sense.

Each snapshot records the DTC data horizon it was built from. That is the
boundary any later validation must measure against, and deriving it here means
no downstream script has to hardcode a date it can only assert by convention.

    python snapshot.py --freeze          # freeze today's predictions
    python snapshot.py --list            # what has been frozen
    python snapshot.py --show 2026-08-21
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

import paths

SNAPSHOT_ROOT = paths.ROOT / "predictions"
METADATA_NAME = "snapshot.json"

# (filename in outputs/, what it claims, required)
FROZEN_ARTIFACTS = [
    ("19_dtc_survival_by_fault_type.csv",
     "time to FIRST occurrence, per fault family", True),
    ("23_dtc_recurrence_by_fault_type.csv",
     "time to NEXT occurrence, chronic vehicles", False),
    ("11_dtc_forecast_by_fault_type.csv",
     "which fault family, binary risk", False),
    ("14_survival_rul_telemetry_relevant_breakdowns_only__hv_b.csv",
     "time to next telemetry-relevant breakdown", False),
    ("07_alarm_index.csv",
     "the shipped chronic-stress ranking", False),
]

DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"


def dtc_horizon(path: Path | None = None) -> str | None:
    """Last day present in the DTC log -- the edge of what was known.

    Resolves DTC_PATH at call time rather than binding it as a default
    argument: a default is captured once at import, which would make the module
    global unoverridable and silently report the wrong horizon for any caller
    pointing at a different DTC pull.
    """
    path = path or DTC_PATH
    if not path.exists():
        return None
    try:
        d = pd.read_csv(path, usecols=["day"])
        return str(pd.to_datetime(d["day"]).max().date())
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT,
                           capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def freeze(when: str | None = None, force: bool = False) -> Path:
    """Copy today's forward-looking predictions into predictions/<date>/."""
    stamp = when or date.today().isoformat()
    dest = SNAPSHOT_ROOT / stamp

    if dest.exists() and not force:
        raise SystemExit(
            f"snapshot {stamp} already exists at {dest}\n"
            f"Snapshots are immutable on purpose -- overwriting one destroys the "
            f"only record of what was predicted before the outcome was known.\n"
            f"Use --force only if you are certain today's snapshot was written "
            f"in error and has not yet been scored."
        )

    horizon = dtc_horizon()
    if horizon is None:
        raise SystemExit(
            f"cannot determine the DTC data horizon ({DTC_PATH} missing or "
            f"unreadable). A snapshot without a horizon cannot be validated "
            f"later, so refusing to write one."
        )

    dest.mkdir(parents=True, exist_ok=True)
    frozen, absent = [], []
    for fname, claim, required in FROZEN_ARTIFACTS:
        src = paths.OUTPUTS / fname
        if not src.exists():
            if required:
                raise SystemExit(
                    f"required artifact {fname} not found in outputs/.\n"
                    f"Run `python run_all.py` before freezing -- a snapshot must "
                    f"capture a complete set of predictions, not a partial one."
                )
            absent.append(fname)
            continue
        shutil.copy2(src, dest / fname)
        rows = max(sum(1 for _ in open(dest / fname, "rb")) - 1, 0)
        frozen.append({"file": fname, "claims": claim, "rows": rows,
                       "bytes": src.stat().st_size})

    meta = {
        "snapshot_date": stamp,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "dtc_data_horizon": horizon,
        "git_commit": _git_commit(),
        "artifacts": frozen,
        "absent": absent,
        "note": ("Immutable. These are the predictions as they stood on "
                 f"{stamp}, built from DTC data through {horizon}. Any DTC "
                 f"observation after {horizon} is genuinely out-of-sample "
                 f"with respect to this snapshot."),
    }
    (dest / METADATA_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"froze {len(frozen)} artifact(s) -> {dest}")
    for a in frozen:
        print(f"   {a['file']:<62} {a['rows']:>5} rows")
    if absent:
        print(f"   not present (skipped): {', '.join(absent)}")
    print(f"\nDTC data horizon: {horizon}")
    print(f"Anything the ECUs raise after {horizon} is out-of-sample for this "
          f"snapshot and is what validate_predictions.py will score against.")
    return dest


def list_snapshots() -> list[Path]:
    if not SNAPSHOT_ROOT.exists():
        return []
    return sorted((d for d in SNAPSHOT_ROOT.iterdir()
                   if d.is_dir() and (d / METADATA_NAME).exists()),
                  key=lambda d: d.name)


def load_metadata(d: Path) -> dict:
    return json.loads((d / METADATA_NAME).read_text(encoding="utf-8"))


def latest_snapshot() -> Path | None:
    snaps = list_snapshots()
    return snaps[-1] if snaps else None


def resolve(artifact: str, snapshot: Path | None = None) -> tuple[Path, str | None]:
    """Where should a validator read `artifact` from, and what horizon applies?

    Returns (path, dtc_data_horizon). Prefers the frozen snapshot; falls back to
    the live outputs/ copy with horizon=None so the caller can warn that what it
    is about to score is mutable and may already have been refitted.
    """
    snap = snapshot or latest_snapshot()
    if snap is not None:
        p = snap / artifact
        if p.exists():
            return p, load_metadata(snap).get("dtc_data_horizon")
    return paths.OUTPUTS / artifact, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true", help="freeze current predictions")
    ap.add_argument("--date", default=None, help="snapshot label (default: today)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing snapshot (destroys evidence)")
    ap.add_argument("--list", action="store_true", help="list frozen snapshots")
    ap.add_argument("--show", metavar="DATE", help="print one snapshot's metadata")
    args = ap.parse_args()

    if args.freeze:
        freeze(args.date, args.force)
        return

    if args.show:
        d = SNAPSHOT_ROOT / args.show
        if not (d / METADATA_NAME).exists():
            raise SystemExit(f"no snapshot at {d}")
        print(json.dumps(load_metadata(d), indent=2))
        return

    snaps = list_snapshots()
    if not snaps:
        print("no snapshots yet.\n\n"
              "Run `python src/snapshot.py --freeze` after a pipeline run to "
              "record what was predicted today. Until a snapshot exists, "
              "prospective validation is scoring files that later runs "
              "overwrite in place.")
        return
    print(f"{'SNAPSHOT':<14} {'DTC HORIZON':<14} {'ARTIFACTS':<10} COMMIT")
    print("-" * 62)
    for d in snaps:
        m = load_metadata(d)
        print(f"{m['snapshot_date']:<14} {str(m.get('dtc_data_horizon')):<14} "
              f"{len(m.get('artifacts', [])):<10} "
              f"{(m.get('git_commit') or '-')[:8]}")


if __name__ == "__main__":
    main()
