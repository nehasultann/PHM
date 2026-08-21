"""
Ingest-layer invariants -- the data-quality decisions everything downstream
silently assumes.

These are the rules the feature builders' docstrings call out as having already
inverted an analysis once ("a single dropout row makes max meaningless"). They
are enforced deep inside private helpers where nothing would notice if they
stopped holding: the pipeline would keep running, the reports would keep
generating, and the numbers would quietly be wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import breakdown_ingest
import s3_features


# --------------------------------------------------------------------------- #
# Zero sentinels: exact zero means "no data" -- except for current
# --------------------------------------------------------------------------- #
def _minimal_rows(**overrides) -> pd.DataFrame:
    """Two rows with valid timestamps, so _clean() keeps them."""
    base_ts = (s3_features.TS_MIN + s3_features.TS_MAX) // 2
    row = {"registration_number": ["MH40TEST01", "MH40TEST01"],
           "gps_time": [base_ts, base_ts + 5],
           "event_datetime": ["2026-05-01", "2026-05-01"]}
    row.update(overrides)
    return pd.DataFrame(row)


def test_exact_zero_voltage_and_soc_become_nan():
    """0 V on a live pack is a dropout, not a reading. Kept, it drags every
    percentile and every mean toward zero."""
    col_v = f"{s3_features.PACKS[0]}_battery_pack_voltage"
    col_soc = f"{s3_features.PACKS[0]}_battery_pack_soc"

    df = _minimal_rows(**{col_v: [0, 690], col_soc: [0, 98]})
    out = s3_features._clean(df)

    assert out[col_v].isna().sum() == 1, "zero voltage must be scrubbed to NaN"
    assert out[col_soc].isna().sum() == 1, "zero SOC must be scrubbed to NaN"
    assert out[col_v].max() == 690, "genuine readings must survive scrubbing"


def test_zero_current_is_preserved_because_it_is_real():
    """11% exact-zero current is a vehicle at rest -- scrubbing it would erase
    every idle period from the duty-cycle features."""
    col_i = f"{s3_features.PACKS[0]}_battery_pack_current"
    assert col_i not in s3_features.ZERO_SENTINEL, (
        "current must never be added to ZERO_SENTINEL -- zero current is a real "
        "measurement (vehicle at rest), not a dropout."
    )

    df = _minimal_rows(**{col_i: [0.0, 12.5]})
    out = s3_features._clean(df)
    assert (out[col_i] == 0).sum() == 1, "zero current must be preserved as-is"


def test_coolant_sensor_sentinels_are_scrubbed():
    """Coolant floors at -10 (sensor sentinel); 0 C is implausible for Nagpur."""
    col = s3_features.COOLANT_COLS[0]
    df = _minimal_rows(**{col: [-10, 0]})
    out = s3_features._clean(df)
    assert out[col].isna().all(), "both -10 and 0 are coolant sentinels"


def test_corrupt_timestamps_are_dropped():
    """gps_time carries epoch-0, year-2038 and year-9032 corruption."""
    df = pd.DataFrame({
        "registration_number": ["MH40TEST01"] * 3,
        "gps_time": [0, 2 ** 40, (s3_features.TS_MIN + s3_features.TS_MAX) // 2],
        "event_datetime": ["2026-05-01"] * 3,
    })
    out = s3_features._clean(df)
    assert len(out) == 1, "only the in-range timestamp may survive"


# --------------------------------------------------------------------------- #
# Breakdown log: the Khapri date-entry bug
# --------------------------------------------------------------------------- #
def test_month_is_recoverable_from_every_report_filename():
    """The month-mismatch guard is inert if the filename parser returns None.

    Khapri's fill-pattern bug incremented the MONTH instead of the DAY; it is
    caught by comparing each parsed date against the month declared in the
    filename. A filename the parser cannot read means those rows are accepted
    unchecked -- so the parser's coverage IS the guard.
    """
    real_names = [
        "KHAPRI RECONCILATION 30 April 26.xlsx",
        "KHAPRI RECONCILATION 30 JUNE 26.xlsx",
        "KHAPRI RECONCILATION 31 JULY 26.xlsx",
        "KHAPRI RECONCILATION 31-5-2026.xlsx",
        "KHAPRI RECONCILATION MARCH 31-03-26.xlsx",
        "B.D REPORT April wathoda 2026.xlsx",
        "B.D REPORT July Lakadganj 2026.xlsx",
        "B.D REPORT June wathoda 2026.xlsx",
        "B.D REPORT MARCH 2026 Lakadganj.xlsx",
        "B.D REPORT May wathoda 2026.xlsx",
    ]
    unparsed = [n for n in real_names
                if breakdown_ingest._month_from_filename(n) is None]
    assert not unparsed, (
        f"no month parsed from {unparsed} -- the date-entry-bug guard silently "
        f"stops filtering for these files."
    )

    assert breakdown_ingest._month_from_filename(
        "KHAPRI RECONCILATION 30 April 26.xlsx") == 4
    assert breakdown_ingest._month_from_filename(
        "B.D REPORT MARCH 2026 Lakadganj.xlsx") == 3


# --------------------------------------------------------------------------- #
# Fault-group normalisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw", ["AC", "Ac", "AC System", "Air Condition", "AC defect"])
def test_air_conditioning_variants_collapse_to_one_category(raw):
    """The raw log spells air-conditioning at least five ways. If these do not
    collapse, every per-category count is fragmented and the Fisher tests in
    fault_network.py lose the events they need."""
    assert breakdown_ingest.normalise_fault_group(raw) == \
        breakdown_ingest.normalise_fault_group("AC")


@pytest.mark.parametrize("raw", ["HV", "HV System", "HV SYSTEM", "HV system"])
def test_high_voltage_variants_collapse_to_one_category(raw):
    assert breakdown_ingest.normalise_fault_group(raw) == \
        breakdown_ingest.normalise_fault_group("HV")


def test_blank_fault_group_is_classified_not_dropped():
    for blank in (None, "", "   "):
        assert breakdown_ingest.normalise_fault_group(blank) == "Other/Unclassified"
