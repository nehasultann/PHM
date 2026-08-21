"""
DTC pull chunking -- coverage and granularity.

Chunk width is a methodological choice, not a performance knob: the
events-summary endpoint collapses every occurrence of a (vehicle, code) inside
the requested window into ONE row, so a wide chunk merges distinct episodes and
overstates their duration. Measured on real data, 20-day chunks produced a
median episode span of 16.09 days; daily chunks produced 0.19 days for the same
three days of fleet activity.

These tests cover the coverage half -- that the requested range is actually
fetched -- because a silently dropped day is indistinguishable from a day on
which nothing happened.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dtc_summary import chunk_bounds


def periods(start: str, end: str, chunk_days: int) -> list[tuple[str, str]]:
    """Reproduce ingest()'s loop: chunk i covers bounds[i] .. bounds[i+1]-1."""
    b = chunk_bounds(start, end, chunk_days)
    return [(b[i].strftime("%Y-%m-%d"),
             (b[i + 1] - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            for i in range(len(b) - 1)]


@pytest.mark.parametrize("chunk_days", [1, 2, 5, 7, 20, 30])
def test_every_day_in_the_range_is_covered_exactly_once(chunk_days):
    """The regression that motivated this module.

    With chunk_days=1 the old guard (`bounds[-1] < end`) left the final day
    uncovered, because date_range lands exactly ON `end` and no sentinel
    boundary was appended.
    """
    start, end = "2026-05-30", "2026-08-11"
    covered: list[pd.Timestamp] = []
    for a, b in periods(start, end, chunk_days):
        covered.extend(pd.date_range(a, b))

    expected = list(pd.date_range(start, end))
    assert covered == expected, (
        f"chunk_days={chunk_days} does not tile [{start}, {end}] exactly once "
        f"-- {len(expected)} days expected, {len(covered)} covered"
    )


def test_final_day_is_never_dropped():
    """Explicit guard on the exact failure: end-date lost with daily chunks."""
    for chunk_days in (1, 3, 20):
        last_covered = periods("2026-05-30", "2026-08-11", chunk_days)[-1][1]
        assert last_covered == "2026-08-11", (
            f"chunk_days={chunk_days} stops at {last_covered}, losing the end date"
        )


def test_single_day_range_produces_one_chunk():
    assert periods("2026-06-01", "2026-06-01", 1) == [("2026-06-01", "2026-06-01")]


def test_chunks_do_not_overlap():
    """An overlap would double-count episodes and inflate the event budget."""
    for chunk_days in (1, 7, 20):
        p = periods("2026-05-30", "2026-08-11", chunk_days)
        for (_, prev_end), (next_start, _) in zip(p, p[1:]):
            assert pd.Timestamp(next_start) == pd.Timestamp(prev_end) + pd.Timedelta(days=1)


def test_daily_chunks_give_one_chunk_per_day():
    p = periods("2026-05-30", "2026-08-11", 1)
    assert len(p) == len(pd.date_range("2026-05-30", "2026-08-11"))
    assert all(a == b for a, b in p), "a daily chunk must start and end on the same day"
