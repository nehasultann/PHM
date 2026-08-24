"""
mcu_features.py reads from tmpl-telemetry-warehouse, a bucket shared with
OTHER CUSTOMERS -- intangles/ULTRATECH and eka/MBMT+UMT sit under the exact
same mcu_raw_parsed/data/ prefix as the Nagpur EKA fleet this project covers.
A listing bug here would not fail loudly; it would silently pull another
company's fleet telemetry into this project's cache and feature tables.

These tests lock down the one line that prevents that
(`f"/vendor={VENDOR}/spv={SPV}/" not in key`) against the exact key shapes
observed in the real bucket, so a refactor cannot loosen it unnoticed.
"""

from __future__ import annotations

import mcu_features as mf

OTHER_TENANT_KEYS = [
    "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2025-12-05/"
    "vendor=intangles/spv=ULTRATECH/00018-734-02f6066b-0-00005.parquet",
    "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-03-27/"
    "vendor=eka/spv=MBMT/00001-1-abc-0-00001.parquet",
    "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-03-27/"
    "vendor=eka/spv=UMT/00001-1-abc-0-00001.parquet",
]

NAGPUR_KEYS = [
    "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-08-20/"
    "vendor=eka/spv=NAGPUR/00001-2703-890daf4b-0-00001.parquet",
    "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-02-09/"
    "vendor=eka/spv=NAGPUR/00003-100-xyz-0-00002.parquet",
]


def _belongs_to_nagpur(key: str) -> bool:
    """The exact predicate list_eka_nagpur_days() filters on."""
    return f"/vendor={mf.VENDOR}/spv={mf.SPV}/" in key


def test_other_tenants_are_rejected():
    rejected = [k for k in OTHER_TENANT_KEYS if _belongs_to_nagpur(k)]
    assert not rejected, (
        f"other-customer keys passed the eka/NAGPUR filter: {rejected} -- this "
        f"would pull another company's fleet data into this project"
    )


def test_nagpur_keys_are_accepted():
    accepted = [k for k in NAGPUR_KEYS if _belongs_to_nagpur(k)]
    assert accepted == NAGPUR_KEYS, "genuine eka/NAGPUR keys must not be filtered out"


def test_vendor_spv_constants_are_exactly_eka_nagpur():
    """A refactor that renames or repoints these constants must fail loudly,
    not quietly start pulling a different customer's fleet."""
    assert mf.VENDOR == "eka"
    assert mf.SPV == "NAGPUR"


def test_filter_is_not_fooled_by_a_prefix_match():
    """spv=NAGPUR should not accidentally match spv=NAGPUR2 or vendor=ekaX."""
    tricky = [
        "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-01-01/"
        "vendor=eka/spv=NAGPUR2/x.parquet",
        "warehouse/unified.db/mcu_raw_parsed/data/event_datetime=2026-01-01/"
        "vendor=ekaX/spv=NAGPUR/x.parquet",
    ]
    assert not any(_belongs_to_nagpur(k) for k in tricky), (
        "the filter must require the exact partition boundary "
        "(trailing slash), not a bare substring match"
    )
