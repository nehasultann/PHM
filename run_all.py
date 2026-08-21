"""
Run the PHM pipeline, in dependency order, and record what actually happened.

    python run_all.py --check          what is stale right now; runs nothing
    python run_all.py                  run every offline stage that is stale
    python run_all.py --all            run every offline stage, stale or not
    python run_all.py --with-ingest    include the S3 / API stages (needs creds)
    python run_all.py --only alarm_index,export_master_report
    python run_all.py --reports        just rebuild the Excel deliverables

WHAT THIS REPLACES
------------------
Running ~20 scripts by hand in an order held in someone's memory. The order
here is derived from the DAG in src/pipeline.py, so it cannot drift from what
the scripts actually consume.

THE MANIFEST
------------
Every run writes outputs/manifest.json: per stage, the script's SHA-256, the
git commit, the exact inputs it consumed (hash + size + row count) and the
outputs it produced. That is what makes "is this deliverable current?" a
question with an answer instead of a guess about file timestamps.

Ingest stages are OFF by default and must be asked for with --with-ingest.
They need AWS credentials or TRANSVOLT_WEBHOOK_TOKEN, they cost real time and
money, and re-pulling is rarely what you want when you are just rebuilding a
report. Everything downstream of them runs fully offline.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Windows defaults stdout to cp1252, which cannot encode the degree signs,
# arrows and box-drawing characters these scripts print -- and redirecting to a
# file makes it worse, since then even the console's own UTF-8 handling is gone.
# Without this, a stage that runs perfectly can still crash the runner on its
# output. Applies to this process only; each child gets PYTHONIOENCODING below.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import paths          # noqa: E402
import pipeline as pl  # noqa: E402


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #
def git_info() -> dict:
    """Commit and dirty-state, so a manifest can be traced to exact code.

    A dirty tree is recorded, not rejected -- this project is actively edited
    and refusing to run would just get the runner bypassed. But an artifact
    built from uncommitted code is marked as such.
    """
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                               text=True, timeout=15)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
    }


def row_count(path: Path) -> int | None:
    """Rows in an artifact, where that is cheap and meaningful.

    Row counts catch a failure mode hashes do not: a stage that "succeeds" but
    silently writes 3 vehicles instead of 247, which is precisely what a
    partial API pull looks like.
    """
    try:
        if path.suffix == ".csv":
            with open(path, "rb") as fh:
                return max(sum(1 for _ in fh) - 1, 0)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return None      # never let bookkeeping break the run
    return None           # .xlsx -- not worth opening a workbook to count


def describe(rel: str) -> dict:
    """Manifest entry for one path. Never raises -- see pl.sha256 on OneDrive."""
    p = paths.ROOT / rel
    try:
        if not p.exists():
            return {"path": rel, "exists": False}
        if p.is_dir():
            files = [f for f in p.rglob("*") if f.is_file()]
            return {"path": rel, "exists": True, "is_dir": True,
                    "n_files": len(files),
                    "bytes": sum(f.stat().st_size for f in files)}
        st = p.stat()
        return {
            "path": rel,
            "exists": True,
            "bytes": st.st_size,
            "modified": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            "sha256": pl.sha256(p),
            "rows": row_count(p),
        }
    except (PermissionError, OSError) as e:
        return {"path": rel, "exists": True, "describe_error": type(e).__name__}


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def run_stage_with_retries(s: pl.Stage, timeout: int, attempts: int) -> dict:
    """Run a stage, retrying a transient failure.

    The dominant failure mode in this environment is not a bug: OneDrive holds
    an exclusive lock on a file it is syncing, pandas' to_csv/to_excel hits
    PermissionError, and the stage dies having done all its real work. Three
    stages failed that way on a clean run of otherwise-correct code. A short
    pause and a second attempt clears it; a genuine error fails all the same,
    just later.
    """
    last: dict = {}
    for attempt in range(1, attempts + 1):
        last = run_stage(s, timeout, attempt=attempt, of=attempts)
        if last["status"] == "ok":
            last["attempts"] = attempt
            return last
        if attempt < attempts:
            wait = 5 * attempt
            print(f"   retrying {s.name} in {wait}s "
                  f"(attempt {attempt + 1} of {attempts}) -- transient file "
                  f"locks are common in this OneDrive-synced folder")
            time.sleep(wait)
    last["attempts"] = attempts
    return last


def run_stage(s: pl.Stage, timeout: int, attempt: int = 1, of: int = 1) -> dict:
    """Run one stage as a subprocess, streaming its output live.

    Scripts are invoked as `python src/<script>.py`, which is exactly how they
    have always been run by hand -- Python puts src/ on sys.path itself, so
    their flat `import paths` style keeps working and nothing about the
    existing scripts had to change to be orchestrated.
    """
    label = f">> {s.name}   ({s.script})"
    if of > 1 and attempt > 1:
        label += f"   [attempt {attempt}/{of}]"
    print(f"\n{'=' * 78}\n{label}")
    if s.note:
        print(f"   {s.note}")
    print("=" * 78, flush=True)

    record = {
        "script": s.script,
        "script_sha256": pl.sha256(s.script_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [describe(i) for i in s.inputs],
    }
    t0 = time.time()

    if not s.script_path.exists():
        record.update(status="failed", exit_code=None, duration_sec=0.0,
                      error=f"script not found: {s.script_path}")
        print(f"   !! script not found: {s.script_path}")
        return record

    # Force UTF-8 in the child too, so its prints never die on a degree sign
    # partway through a long run.
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.Popen(
            [sys.executable, str(Path("src") / s.script)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=child_env,
        )
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            tail.append(line.rstrip("\n"))
            if len(tail) > 40:
                tail.pop(0)
        code = proc.wait(timeout=timeout)
        record["exit_code"] = code
        record["status"] = "ok" if code == 0 else "failed"
        record["output_tail"] = tail
    except subprocess.TimeoutExpired:
        proc.kill()
        record.update(status="failed", exit_code=None,
                      error=f"timed out after {timeout}s")
        print(f"   !! TIMEOUT after {timeout}s")
    except Exception as e:                       # noqa: BLE001
        record.update(status="failed", exit_code=None, error=repr(e))
        print(f"   !! {e!r}")

    record["duration_sec"] = round(time.time() - t0, 1)
    record["outputs"] = [describe(o) for o in s.outputs]

    if record["status"] == "ok":
        missing = [d["path"] for d in record["outputs"] if not d["exists"]]
        if missing:
            # Exit code 0 but no artifact is a silent failure, and it is the
            # kind this project is most exposed to -- a script that catches its
            # own error, prints a note and returns cleanly.
            record["status"] = "failed"
            record["error"] = f"exited 0 but produced nothing: {', '.join(missing)}"
            print(f"   !! exited 0 but did not write: {', '.join(missing)}")

    flag = {"ok": "OK", "failed": "FAILED"}[record["status"]]
    print(f"   [{flag}] {s.name} in {record['duration_sec']}s")
    return record


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
STATUS_ORDER = {"MISSING": 0, "STALE": 1, "NO-ARTIFACT": 2, "OK": 3}


def print_check(stages: list[pl.Stage], manifest: dict) -> list[pl.Stage]:
    print(f"\n{'STATUS':<12} {'STAGE':<28} REASON")
    print("-" * 96)
    stale: list[pl.Stage] = []
    for s in stages:
        status, reason = pl.stage_status(s, manifest)
        if status in ("STALE", "MISSING"):
            stale.append(s)
        creds = "  [needs creds]" if s.needs_creds else ""
        print(f"{status:<12} {s.name:<28} {reason}{creds}")

    print("-" * 96)
    missing_nb = [o for o in pl.NOTEBOOK_OUTPUTS if not (paths.ROOT / o).exists()]
    print(f"notebook-produced (not orchestrated): "
          f"{', '.join(Path(o).name for o in pl.NOTEBOOK_OUTPUTS)}"
          f"{'  MISSING: ' + str(missing_nb) if missing_nb else '  present'}")

    if manifest:
        g = manifest.get("git", {})
        print(f"last manifested run: {manifest.get('generated_at', '?')}  "
              f"commit {(g.get('commit') or '?')[:8]}"
              f"{' (dirty)' if g.get('dirty') else ''}")
    else:
        print("no manifest yet -- staleness above is from file timestamps alone")
    return stale


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the PHM pipeline in dependency order.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="report staleness and exit without running anything")
    ap.add_argument("--all", action="store_true",
                    help="run every selected stage, not just the stale ones")
    ap.add_argument("--with-ingest", action="store_true",
                    help="include stages that need AWS / API credentials")
    ap.add_argument("--only", default="",
                    help="comma-separated stage names (implies --all for those)")
    ap.add_argument("--reports", action="store_true",
                    help="only the export_* stages -- rebuild the deliverables")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a stage fails (default: stop)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan without executing")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="per-stage timeout in seconds (default 3600)")
    ap.add_argument("--retries", type=int, default=2,
                    help="attempts per stage (default 2; OneDrive file locks "
                         "are transient and usually clear on the second try)")
    args = ap.parse_args()

    # ---- select stages -----------------------------------------------------
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        try:
            selected = [pl.by_name(n) for n in names]
        except KeyError as e:
            print(e)
            return 2
        run_all_selected = True
    elif args.reports:
        selected = [s for s in pl.REPORTS]
        run_all_selected = args.all
    else:
        selected = [s for s in pl.STAGES if s.default]
        if not args.with_ingest:
            selected = [s for s in selected if not s.needs_creds]
        run_all_selected = args.all

    selected = pl.topo_sort(selected)
    manifest = pl.load_manifest()

    # ---- check mode --------------------------------------------------------
    if args.check:
        # Report on everything, not just what a run would select, so --check is
        # a complete picture of the project's state.
        print_check(pl.topo_sort([s for s in pl.STAGES]), manifest)
        return 0

    stale = print_check(selected, manifest)
    to_run = selected if run_all_selected else [s for s in stale if s in selected]

    skipped_creds = [s for s in pl.STAGES
                     if s.default and s.needs_creds and not args.with_ingest]
    if skipped_creds and not args.only:
        print(f"\nskipping {len(skipped_creds)} ingest stage(s) "
              f"({', '.join(s.name for s in skipped_creds)}) -- pass --with-ingest "
              f"to refresh source data")

    if not to_run:
        print("\nnothing to do -- everything selected is up to date.")
        return 0

    print(f"\nplan: {len(to_run)} stage(s) -> "
          f"{' -> '.join(s.name for s in to_run)}")
    if args.dry_run:
        print("(dry run -- nothing executed)")
        return 0

    # ---- execute -----------------------------------------------------------
    t0 = time.time()
    results: dict = dict(manifest.get("stages", {}))
    failed: list[str] = []
    for s in to_run:
        rec = run_stage_with_retries(s, args.timeout, args.retries)
        results[s.name] = rec
        if rec["status"] == "failed":
            failed.append(s.name)
            if not args.keep_going:
                print(f"\nSTOPPING at first failure ({s.name}). "
                      f"Downstream stages would consume a stale or missing input. "
                      f"Use --keep-going to override.")
                break

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "host": platform.node(),
        "duration_sec": round(time.time() - t0, 1),
        "stages": results,
    }
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    pl.MANIFEST_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    ok = [n for n in (s.name for s in to_run) if results.get(n, {}).get("status") == "ok"]
    print(f"\n{'=' * 78}")
    print(f"ran {len(ok)}/{len(to_run)} stage(s) successfully in {out['duration_sec']}s")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
    print(f"manifest: {pl.MANIFEST_PATH}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
