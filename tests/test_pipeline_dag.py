"""
The DAG must describe reality.

src/pipeline.py is only useful if its declarations are true. A stage that
under-declares its inputs will be reported OK when it is stale; a stage
pointing at a renamed script will fail only when someone finally runs it. These
tests keep the map honest about the territory.
"""

from __future__ import annotations

from pathlib import Path

import pipeline as pl


def test_every_stage_script_exists():
    missing = [(s.name, s.script) for s in pl.STAGES if not s.script_path.exists()]
    assert not missing, f"stages point at scripts that do not exist: {missing}"


def test_stage_names_are_unique():
    names = [s.name for s in pl.STAGES]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"duplicate stage names: {dupes}"


def test_no_artifact_has_two_producers():
    """Two stages writing the same file makes execution order silently
    load-bearing and staleness undecidable."""
    seen: dict[str, str] = {}
    clashes = []
    for s in pl.STAGES:
        for o in s.outputs:
            if o in seen:
                clashes.append((o, seen[o], s.name))
            seen[o] = s.name
    assert not clashes, f"artifact produced by more than one stage: {clashes}"


def test_dag_is_acyclic_and_orders_producers_first():
    ordered = pl.topo_sort(list(pl.STAGES))       # raises on a cycle
    assert len(ordered) == len(pl.STAGES)

    position = {s.name: i for i, s in enumerate(ordered)}
    producer = {o: s.name for s in pl.STAGES for o in s.outputs}
    for s in pl.STAGES:
        for i in s.inputs:
            if i in producer and producer[i] != s.name:
                assert position[producer[i]] < position[s.name], (
                    f"{s.name} consumes {i} but is ordered before its producer "
                    f"{producer[i]}"
                )


def test_every_declared_input_is_produced_or_is_a_real_source_file():
    """An input that nothing produces must be a genuine external source.

    Catches the typo case -- a misspelled input path is simply never newer than
    the output, so the stage reports OK forever and the drift it was meant to
    detect goes unnoticed.
    """
    produced = {o for s in pl.STAGES for o in s.outputs}
    orphans = []
    for s in pl.STAGES:
        for i in s.inputs:
            if i in produced:
                continue
            if (pl.paths.ROOT / i).exists():
                continue                     # a real raw/source path
            orphans.append((s.name, i))
    assert not orphans, (
        f"inputs that are neither produced by a stage nor present on disk "
        f"(likely typos): {orphans}"
    )


def test_reporting_stages_never_require_credentials():
    """The deliverables must be rebuildable offline. If a report ever needs the
    network, a depot cannot regenerate it from cached data."""
    online_reports = [s.name for s in pl.REPORTS if s.needs_creds]
    assert not online_reports, (
        f"reporting stages must run offline, these do not: {online_reports}"
    )


def test_stage_status_reports_missing_for_an_unproduced_artifact(tmp_path):
    ghost = pl.Stage("ghost", "alarm_index.py",
                     outputs=("outputs/__does_not_exist__.csv",))
    status, reason = pl.stage_status(ghost, {})
    assert status == "MISSING"
    assert "__does_not_exist__" in reason


def test_stage_with_no_outputs_is_reported_as_no_artifact():
    advisory = pl.Stage("advisory", "phase2_eval.py")
    status, _ = pl.stage_status(advisory, {})
    assert status == "NO-ARTIFACT"


def test_sha256_refuses_to_read_an_enormous_file(tmp_path, monkeypatch):
    """data/raw/ holds a 14.6 GB CSV. Hashing it would stall every --check."""
    big = tmp_path / "big.csv"
    big.write_bytes(b"x" * 2048)
    monkeypatch.setattr(pl, "MAX_HASH_BYTES", 1024)
    assert pl.sha256(big).startswith("skipped-too-large:")


def test_notebook_outputs_are_declared_not_silently_unmanaged():
    """01_ and 02_ come from the Phase 1 notebook. They must stay visible to
    --check, or they look like artifacts nobody is responsible for."""
    assert pl.NOTEBOOK_OUTPUTS
    produced = {o for s in pl.STAGES for o in s.outputs}
    for o in pl.NOTEBOOK_OUTPUTS:
        assert o not in produced, f"{o} is notebook-produced; no stage should claim it"
        assert Path(o).name.startswith(("01_", "02_"))
