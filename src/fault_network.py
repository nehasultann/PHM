"""
Vehicle <-> DTC-code <-> breakdown-category network analysis -- finds whether
vehicles cluster by a SHARED fault/breakdown signature, and which DTC codes
actually associate with which breakdown categories fleet-wide, instead of
scoring every vehicle independently the way every other model in this
project does.

WHY CLASSICAL NETWORK METHODS, NOT A TRAINED GNN
----------------------------------------------------
~250 vehicles, ~20 usable DTC codes, ~9 breakdown categories -- a few hundred
nodes total. That is the same variance-limited regime that has made every
many-parameter model in this project lose to a low-parameter baseline
(README S6.1): a trained GNN has MORE learnable parameters than LightGBM,
not fewer, so it would very likely reproduce that same losing pattern. This
uses Jaccard similarity + hierarchical clustering (vehicle grouping) and
Fisher's exact test / odds ratio (DTC <-> breakdown linkage) instead -- zero
learned parameters, zero new dependencies (scipy + sklearn, already
installed).

WHAT THIS ANSWERS THAT NOTHING ELSE IN THIS PROJECT DOES
------------------------------------------------------------
Every existing model scores vehicles independently. This asks a different
question: do vehicles cluster into groups with a shared fault+breakdown
signature (e.g. a depot-specific or batch-specific pattern), and which DTC
codes actually co-occur with which breakdown categories fleet-wide -- beyond
the 3 hand-mapped categories in export_fleet_report.py's TICKET_MATCH.

CAVEATS
--------
  * DTC coverage is 249 vehicles; breakdown coverage is 144 -- vehicles
    without a breakdown-log entry are treated as "no breakdown of this
    category", which conflates "genuinely fault-free" with "not in the log
    at all". Read cluster breakdown-category prevalence as a lower bound.
  * DTC 90.91 (motor overheat, 98% of the fleet) and its HVAC counterparts
    are excluded from the signature the same way dtc_forecast.py excludes
    them from binary targets -- near-universal codes carry no discriminative
    signal, only noise, for clustering.
  * Fisher's exact test + FDR correction (reusing correlation_matrix.py's
    fdr_bh) guards the association table the same way every other
    correlation claim in this project is guarded.

    python fault_network.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact
from sklearn.metrics import silhouette_score

import paths
from correlation_matrix import fdr_bh

DTC_PATH = paths.DATA_PROCESSED / "dtc_summary.csv"
BREAKDOWN_PATH = paths.DATA_PROCESSED / "breakdown_events.csv"

MIN_PREVALENCE = 5     # a code/category on fewer than this many vehicles carries no signal
MAX_PREVALENCE_FRAC = 0.80  # near-universal codes (e.g. 90.91, 98% of fleet) are noise, not signal
MIN_ASSOC_N = 10       # minimum vehicles with the code (or the category) to test an association

CLUSTER_OUT = paths.OUTPUTS / "21_vehicle_fault_clusters.csv"
ASSOC_OUT = paths.OUTPUTS / "22_dtc_breakdown_associations.csv"


def build_signature() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dtc = pd.read_csv(DTC_PATH)
    dtc["dtc_code"] = dtc["dtc_code"].astype(str)
    n_veh_dtc = dtc.vehicle_number.nunique()

    veh_dtc = (pd.crosstab(dtc.vehicle_number, dtc.dtc_code) > 0).astype(int)
    prevalence = veh_dtc.mean()
    keep_dtc = prevalence[(veh_dtc.sum() >= MIN_PREVALENCE) & (prevalence <= MAX_PREVALENCE_FRAC)].index
    dropped = set(veh_dtc.columns) - set(keep_dtc)
    if dropped:
        print(f"  dropped near-universal/too-rare DTC codes from signature: {sorted(dropped)}")
    veh_dtc = veh_dtc[keep_dtc].add_prefix("dtc_")

    bd = pd.read_csv(BREAKDOWN_PATH)
    veh_bd = (pd.crosstab(bd.vehicle, bd.fault_category) > 0).astype(int)
    keep_bd = veh_bd.columns[veh_bd.sum() >= MIN_PREVALENCE]
    veh_bd = veh_bd[keep_bd].add_prefix("bd_")

    sig = veh_dtc.join(veh_bd, how="outer").fillna(0).astype(int)
    print(f"signature matrix: {len(sig)} vehicles x {len(sig.columns)} features "
         f"({len(keep_dtc)} DTC codes, {len(keep_bd)} breakdown categories)")
    print(f"  DTC coverage: {n_veh_dtc} vehicles | breakdown coverage: {bd.vehicle.nunique()} vehicles\n")
    return sig, dtc, bd


def cluster_vehicles(sig: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, int, float]:
    # vehicles with zero signal (no DTC of interest, no breakdown) aren't a
    # real "cluster" -- they'd falsely look identical to each other on pure
    # absence. Held out of clustering, reported separately.
    active = sig[sig.sum(axis=1) > 0]
    inactive_n = len(sig) - len(active)
    print(f"{len(active)} vehicles have at least one qualifying DTC/breakdown signal "
         f"({inactive_n} excluded from clustering -- no signal, not necessarily healthy)\n")

    dist = pdist(active.values, metric="jaccard")
    dist = np.nan_to_num(dist, nan=1.0)   # two all-zero rows -> undefined Jaccard; treat as maximally dissimilar
    Z = linkage(dist, method="average")
    dist_sq = squareform(dist)

    best_k, best_score = None, -1.0
    for k in range(2, min(11, len(active))):
        labels = fcluster(Z, k, criterion="maxclust")
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(dist_sq, labels, metric="precomputed")
        if score > best_score:
            best_k, best_score = k, score
    labels = fcluster(Z, best_k, criterion="maxclust")
    print(f"selected k={best_k} clusters by silhouette score ({best_score:.3f}, "
         f"swept k=2..{min(10, len(active)-1)})\n")
    return active, labels, best_k, best_score


def summarise_clusters(active: pd.DataFrame, labels: np.ndarray, bd: pd.DataFrame) -> pd.DataFrame:
    veh_depot = bd.groupby("vehicle").depot.agg(lambda s: s.mode().iat[0] if len(s.mode()) else None)

    rows = []
    print("=== CLUSTER SUMMARY ===")
    for cid in sorted(set(labels)):
        members = active.index[labels == cid]
        block = active.loc[members]
        prevalence = block.mean().sort_values(ascending=False)
        top = prevalence[prevalence > 0].head(6)
        depots = veh_depot.reindex(members).value_counts(dropna=True)
        dom_depot = f"{depots.index[0]} ({depots.iloc[0]}/{depots.sum()})" if len(depots) else "(no breakdown-log match)"
        print(f"\ncluster {cid}  --  {len(members)} vehicles")
        print(f"  dominant signature: " + ", ".join(f"{k}={v*100:.0f}%" for k, v in top.items()))
        print(f"  dominant depot: {dom_depot}")
        for v in members:
            rows.append({"veh": v, "cluster": cid, "cluster_size": len(members),
                        "dominant_signature": ", ".join(top.index[:3])})
    return pd.DataFrame(rows)


def dtc_breakdown_associations(dtc: pd.DataFrame, bd: pd.DataFrame) -> pd.DataFrame:
    veh_dtc_set = dtc.groupby("vehicle_number").dtc_code.apply(set)
    veh_bd_set = bd.groupby("vehicle").fault_category.apply(set)
    fleet = sorted(set(veh_dtc_set.index) | set(veh_bd_set.index))

    code_counts = dtc.groupby("dtc_code").vehicle_number.nunique()
    codes = code_counts[(code_counts >= MIN_ASSOC_N)
                        & (code_counts <= MAX_PREVALENCE_FRAC * dtc.vehicle_number.nunique())].index
    cat_counts = bd.groupby("fault_category").vehicle.nunique()
    cats = cat_counts[cat_counts >= MIN_ASSOC_N].index

    has_code = {c: np.array([c in veh_dtc_set.get(v, set()) for v in fleet]) for c in codes}
    has_cat = {c: np.array([c in veh_bd_set.get(v, set()) for v in fleet]) for c in cats}

    rows = []
    for code, hc in has_code.items():
        for cat, hb in has_cat.items():
            table = pd.crosstab(hc, hb).reindex(index=[False, True], columns=[False, True], fill_value=0)
            odds, p = fisher_exact(table.values)
            rows.append({"dtc_code": code, "breakdown_category": cat, "odds_ratio": round(odds, 3),
                        "p": p, "n_both": int((hc & hb).sum()), "n_code_only": int(hc.sum()),
                        "n_category_only": int(hb.sum()), "n_fleet_tested": len(fleet)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_fdr"] = fdr_bh(out["p"].values)
        out["significant"] = out["p_fdr"] < 0.05
        out = out.sort_values("p_fdr")
    return out


def main() -> None:
    sig, dtc, bd = build_signature()

    active, labels, k, score = cluster_vehicles(sig)
    cluster_df = summarise_clusters(active, labels, bd)
    cluster_df.to_csv(CLUSTER_OUT, index=False)
    print(f"\nwrote {CLUSTER_OUT}  ({len(cluster_df)} vehicles, {k} clusters)")

    print("\n=== DTC <-> BREAKDOWN-CATEGORY ASSOCIATION (Fisher's exact, FDR-corrected) ===")
    assoc = dtc_breakdown_associations(dtc, bd)
    if assoc.empty:
        print("  no (code, category) pair had enough vehicles on both sides to test.")
    else:
        sig_assoc = assoc[assoc.significant]
        if sig_assoc.empty:
            print(f"  {len(assoc)} pairs tested, none survive FDR correction (p_fdr < 0.05).")
        else:
            print(f"  {len(sig_assoc)}/{len(assoc)} pairs survive FDR correction:")
            print(sig_assoc[["dtc_code", "breakdown_category", "odds_ratio", "p_fdr", "n_both"]]
                 .to_string(index=False))
        assoc.round(4).to_csv(ASSOC_OUT, index=False)
        print(f"\nwrote {ASSOC_OUT}  ({len(assoc)} pairs tested)")


if __name__ == "__main__":
    main()
