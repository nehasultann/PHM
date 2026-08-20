"""
Central path resolution for the repository.

Every script imports its file locations from here instead of hardcoding
relative strings, so the layout can be moved or restructured once and every
script keeps working. Paths resolve from THIS file's location, not from the
process's current working directory, so scripts run correctly whether invoked
as `python src/alarm_index.py` from the repo root or `python alarm_index.py`
from inside src/.

Layout:
    data/raw/         source exports as received (tickets, S3 inventory, DTC pulls)
    data/processed/   engineered feature tables (parquet/csv) -- pipeline outputs
    data/cache/        per-day/per-object caches from the ingest scripts
    outputs/           model results -- rankings, worklists, the deliverables
    notebooks/          the audited Phase 1 notebook
    src/                all pipeline and model code (this directory)
    telemetry_raw_parquet/   legacy local raw extract, superseded by S3 ingest,
                             left at repo root (10k+ small files; not worth an
                             OneDrive re-sync to relocate)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"
NOTEBOOKS = ROOT / "notebooks"

TELEMETRY_ROOT_LEGACY = ROOT / "telemetry_raw_parquet"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_CACHE, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
