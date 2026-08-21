"""
Snapshot immutability -- the property the whole feedback loop rests on.

A prospective validation is only prospective if the predictions it scores were
fixed before the outcome was observable. That is not a claim code can make in a
comment; it has to be enforced. These tests cover the ways it could quietly
stop being true.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import snapshot


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Redirect snapshot.py at a temporary tree, never the real predictions/."""
    outputs = tmp_path / "outputs"
    processed = tmp_path / "data" / "processed"
    outputs.mkdir(parents=True)
    processed.mkdir(parents=True)

    monkeypatch.setattr(snapshot, "SNAPSHOT_ROOT", tmp_path / "predictions")
    monkeypatch.setattr(snapshot, "DTC_PATH", processed / "dtc_summary.csv")
    monkeypatch.setattr(snapshot.paths, "OUTPUTS", outputs)

    pd.DataFrame({
        "vehicle_number": ["MH40DC0001", "MH40DC0002"],
        "day": ["2026-06-01", "2026-08-11"],
    }).to_csv(processed / "dtc_summary.csv", index=False)

    (outputs / "19_dtc_survival_by_fault_type.csv").write_text(
        "veh,any_bms_fault__p_within_30d\nMH40DC0001,0.42\n", encoding="utf-8")
    return tmp_path


def test_freeze_records_the_dtc_horizon_it_was_built_from(sandbox):
    dest = snapshot.freeze("2026-08-21")
    meta = json.loads((dest / snapshot.METADATA_NAME).read_text(encoding="utf-8"))

    assert meta["dtc_data_horizon"] == "2026-08-11", (
        "the horizon is what later validation measures out-of-sample against; "
        "without it a snapshot cannot be scored honestly."
    )
    assert meta["snapshot_date"] == "2026-08-21"
    assert any(a["file"].startswith("19_") for a in meta["artifacts"])


def test_freeze_refuses_to_overwrite_an_existing_snapshot(sandbox):
    snapshot.freeze("2026-08-21")
    with pytest.raises(SystemExit, match="already exists"):
        snapshot.freeze("2026-08-21")


def test_frozen_copy_is_independent_of_later_pipeline_runs(sandbox):
    """The whole point: rewriting outputs/ must not touch what was frozen."""
    dest = snapshot.freeze("2026-08-21")
    frozen = (dest / "19_dtc_survival_by_fault_type.csv").read_text(encoding="utf-8")

    # simulate the next `python run_all.py` refitting and rewriting the file
    (snapshot.paths.OUTPUTS / "19_dtc_survival_by_fault_type.csv").write_text(
        "veh,any_bms_fault__p_within_30d\nMH40DC0001,0.99\n", encoding="utf-8")

    still = (dest / "19_dtc_survival_by_fault_type.csv").read_text(encoding="utf-8")
    assert still == frozen
    assert "0.42" in still and "0.99" not in still


def test_freeze_refuses_when_a_required_artifact_is_missing(sandbox):
    (snapshot.paths.OUTPUTS / "19_dtc_survival_by_fault_type.csv").unlink()
    with pytest.raises(SystemExit, match="required artifact"):
        snapshot.freeze("2026-08-21")


def test_freeze_refuses_without_a_dtc_horizon(sandbox):
    snapshot.DTC_PATH.unlink()
    with pytest.raises(SystemExit, match="horizon"):
        snapshot.freeze("2026-08-21")


def test_resolve_prefers_the_frozen_copy_and_returns_its_horizon(sandbox):
    snapshot.freeze("2026-08-21")
    path, horizon = snapshot.resolve("19_dtc_survival_by_fault_type.csv")

    assert path.parent.name == "2026-08-21"
    assert horizon == "2026-08-11"


def test_resolve_falls_back_to_live_outputs_with_no_horizon(sandbox):
    """A None horizon is the caller's cue to warn that the file is mutable."""
    path, horizon = snapshot.resolve("19_dtc_survival_by_fault_type.csv")

    assert path.parent == snapshot.paths.OUTPUTS
    assert horizon is None, (
        "falling back to a live, overwritable file must not report a horizon -- "
        "that is what distinguishes a real prospective check from a backtest."
    )


def test_latest_snapshot_picks_the_most_recent_date(sandbox):
    snapshot.freeze("2026-08-19")
    snapshot.freeze("2026-08-21")
    snapshot.freeze("2026-08-20")

    assert snapshot.latest_snapshot().name == "2026-08-21"
    assert [d.name for d in snapshot.list_snapshots()] == \
        ["2026-08-19", "2026-08-20", "2026-08-21"]
