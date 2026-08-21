"""
The leakage boundaries, asserted in code instead of in prose.

Every forecasting module in this project documents its feature/target split in
a docstring and then enforces it with a pair of module-level date constants.
That is one careless edit away from silent catastrophe: widen FEATURE_END by a
month and every metric in the project improves, the docstring still says the
split is clean, and nothing anywhere complains. alarm_propensity.py's own
docstring spells out the failure mode -- same-window features and targets score
~0.99 and mean nothing.

These tests are the tripwire. They do not check that the models are good; they
check that the thing which makes the numbers meaningful at all is still true.
"""

from __future__ import annotations

import pandas as pd
import pytest

import alarm_propensity
import dtc_forecast
import dtc_propensity
import dtc_survival
import paths
import survival_model


def _ts(v) -> pd.Timestamp:
    return pd.Timestamp(v)


# --------------------------------------------------------------------------- #
# The forward split: features must end strictly before targets begin
# --------------------------------------------------------------------------- #
def test_alarm_propensity_windows_are_disjoint_and_forward():
    """alarm_propensity.py: "FEATURE_END < TARGET_START, always"."""
    assert _ts(alarm_propensity.FEATURE_END) < _ts(alarm_propensity.TARGET_START), (
        "alarm burden is a deterministic function of the telemetry the features "
        "are built from -- overlapping windows make this model circular and its "
        "score meaningless."
    )
    assert _ts(alarm_propensity.FEATURE_START) < _ts(alarm_propensity.FEATURE_END)
    assert _ts(alarm_propensity.TARGET_START) < _ts(alarm_propensity.TARGET_END)


@pytest.mark.parametrize("mod", [dtc_forecast, dtc_propensity],
                         ids=["dtc_forecast", "dtc_propensity"])
def test_dtc_features_end_before_any_dtc_data_exists(mod):
    """The DTC models' whole leak-free claim is that features predate the DTC log.

    Asserted against the real dtc_summary.csv rather than a hardcoded date, so
    that re-pulling DTC data over a WIDER window (which would silently
    invalidate the split) fails here instead of quietly producing a better
    number.
    """
    dtc_path = paths.DATA_PROCESSED / "dtc_summary.csv"
    if not dtc_path.exists():
        pytest.skip("dtc_summary.csv not present -- run the dtc_summary stage")

    dtc = pd.read_csv(dtc_path, usecols=["day"])
    first_dtc_day = pd.to_datetime(dtc["day"]).min()

    assert _ts(mod.FEATURE_END) < first_dtc_day, (
        f"{mod.__name__}: FEATURE_END={mod.FEATURE_END} is not strictly before "
        f"the first DTC observation ({first_dtc_day.date()}). Features and "
        f"target now overlap in time and the 'no possible leakage path' claim "
        f"in the module docstring is false."
    )
    assert _ts(mod.FEATURE_START) < _ts(mod.FEATURE_END)


# --------------------------------------------------------------------------- #
# Survival: time at risk must start where the features stop
# --------------------------------------------------------------------------- #
def test_dtc_survival_origin_is_the_day_after_features_end():
    """Zero-gap, zero-overlap: origin == FEATURE_END + 1 day, exactly."""
    assert dtc_survival.ORIGIN == _ts(dtc_forecast.FEATURE_END) + pd.Timedelta(days=1), (
        "dtc_survival.py measures time-at-risk from the day after the feature "
        "window closes. A gap wastes observation time; an overlap leaks."
    )


def test_survival_model_features_are_strictly_pre_origin():
    """survival_model.py takes covariates from the 30 days BEFORE the origin."""
    assert survival_model.ORIGIN < survival_model.HORIZON

    feature_end = survival_model.ORIGIN - pd.Timedelta(days=1)
    feature_start = survival_model.ORIGIN - pd.Timedelta(
        days=survival_model.FEATURE_WINDOW_DAYS)

    assert feature_start < feature_end < survival_model.ORIGIN, (
        "covariates must be fully observed before the clock starts, or the "
        "features can encode the event they are supposed to predict."
    )
    assert survival_model.FEATURE_WINDOW_DAYS > 0


# --------------------------------------------------------------------------- #
# The mechanism itself: windowing must actually exclude out-of-window rows
# --------------------------------------------------------------------------- #
def test_vehicle_features_ignores_rows_outside_the_window():
    """A boundary is only as good as the function that applies it.

    Builds two identical feature frames that differ ONLY in data placed after
    the window closes. If windowing works, the features are identical -- which
    is the property every "features end at X" claim in this project rests on.
    """
    import numpy as np
    import vehicle_risk as vr

    days = pd.date_range("2026-02-05", "2026-06-30", freq="D")
    rng = np.random.default_rng(0)

    base = pd.DataFrame({
        "veh": "MH40TEST01",
        "day": days,
        "hours_logged": 10.0,
        "arr_dose_rate": rng.uniform(20, 40, len(days)),
        "tmax_excess": rng.uniform(0, 5, len(days)),
        "tgrad_p95": rng.uniform(1, 4, len(days)),
        "coolant_dt_underload": rng.uniform(0, 2, len(days)),
        "soc_spread_p95": rng.uniform(5, 15, len(days)),
    })

    contaminated = base.copy()
    after = contaminated["day"] > pd.Timestamp("2026-05-29")
    # A wild post-window excursion. It must not move a single feature.
    contaminated.loc[after, "arr_dose_rate"] = 9999.0
    contaminated.loc[after, "soc_spread_p95"] = 9999.0

    clean_feats = vr.vehicle_features(base, "2026-02-05", "2026-05-29")
    dirty_feats = vr.vehicle_features(contaminated, "2026-02-05", "2026-05-29")

    pd.testing.assert_frame_equal(clean_feats, dirty_feats)
