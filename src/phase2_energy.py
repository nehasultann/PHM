"""
Join voltrack_jobs.esc (energy / distance / efficiency) onto the raw-telemetry
feature table and test whether energy features add predictive value.

Per direction:
  * raw signal comes only from eka_raw_parsed_bms (daily_features_s3.parquet)
  * energy comes from voltrack_jobs.esc
  * round_trip_efficiency is NOT used -- its cycle calculations are incomplete

Constraint to keep in view: esc starts 2026-05-01 while telemetry starts
2026-02-05, so the joined window is roughly May 1 -> Aug 5. That is a much
shorter panel, and it overlaps the July ticketing regime change, so the stable
evaluation window shrinks considerably.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

import paths
from phm_labels import load_interventions, event_sets, forward_label, add_history_features

HORIZON = 14
RANDOM_STATE = 42
STABLE_END = pd.Timestamp("2026-07-01")
BURN_IN = 21          # shorter than Phase 1's 30 -- the joined panel is short

ENERGY_BASE = ["energy_consumed_kwh", "energy_stored_kwh", "distance_km",
               "efficiency_consumed_kwh_per_km", "soh_esc"]


def build() -> pd.DataFrame:
    tel = pd.read_parquet(paths.DATA_PROCESSED / "daily_features_s3.parquet")
    tel["day"] = pd.to_datetime(tel["day"])
    esc = pd.read_parquet(paths.DATA_PROCESSED / "esc_daily.parquet")
    esc["day"] = pd.to_datetime(esc["day"])

    # Respect upstream QC: outlier rows have near-zero distance or absurd
    # efficiency and would poison any trend.
    esc.loc[esc.is_outlier, ["efficiency_consumed_kwh_per_km",
                             "energy_consumed_kwh", "distance_km"]] = np.nan
    esc = esc.rename(columns={"soh": "soh_esc"})
    esc = esc[["veh", "day"] + ENERGY_BASE]

    df = tel.merge(esc, on=["veh", "day"], how="left")
    print(f"telemetry rows {len(tel):,} | esc rows {len(esc):,} | joined {len(df):,}")
    ov = df.dropna(subset=["efficiency_consumed_kwh_per_km"])
    print(f"rows with efficiency: {len(ov):,} ({len(ov)/len(df)*100:.1f}%) | "
          f"{ov.day.min().date()} -> {ov.day.max().date()} | {ov.veh.nunique()} vehicles")
    return df


def rolling(df: pd.DataFrame, windows=(7, 30)) -> pd.DataFrame:
    cols = [c for c in df.columns
            if c not in {"veh", "day"} and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for veh, g in df.groupby("veh", sort=False):
        g = g.sort_values("day").set_index("day")
        acc = pd.DataFrame(index=g.index)
        acc["veh"] = veh
        for w in windows:
            acc = acc.join(g[cols].rolling(f"{w}D", min_periods=2).mean()
                           .add_suffix(f"_{w}d"))
        for c in cols:
            acc[f"{c}_trend"] = acc[f"{c}_{windows[0]}d"] - acc[f"{c}_{windows[-1]}d"]
        acc["days_observed"] = np.arange(1, len(g) + 1)
        out.append(acc.reset_index())
    return df.merge(pd.concat(out, ignore_index=True), on=["veh", "day"], how="left")


def model():
    return lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=RANDOM_STATE, verbose=-1)


def p_at_k(df, score, k=10):
    d = df.assign(_s=np.asarray(score))
    d["_w"] = d.day.dt.to_period("W")
    hits = tot = 0
    for _, g in d.groupby("_w"):
        sel = g.sort_values("_s", ascending=False).drop_duplicates("veh").head(k)
        hits += sel.y.sum()
        tot += len(sel)
    return hits / tot if tot else np.nan


def cv(frame, feats, label):
    a, p, ap = [], [], []
    for tr_i, te_i in GroupKFold(5).split(frame[feats], frame.y, groups=frame.veh):
        tr, te = frame.iloc[tr_i], frame.iloc[te_i]
        if te.y.nunique() < 2:
            continue
        m = model().fit(tr[feats], tr.y)
        s = m.predict_proba(te[feats])[:, 1]
        a.append(roc_auc_score(te.y, s))
        ap.append(average_precision_score(te.y, s))
        p.append(p_at_k(te, s))
    return {"model": label, "n_feat": len(feats),
            "AUC": f"{np.mean(a):.3f} ± {np.std(a):.3f}",
            "PR-AUC": f"{np.mean(ap):.3f}",
            "P@10": f"{np.mean(p):.3f} ± {np.std(p):.3f}", "_p": np.mean(p)}


def main() -> None:
    df = rolling(build())
    csv, _ = load_interventions()
    targets = event_sets(csv, set(df.veh.unique()))

    frame = df[df.days_observed >= BURN_IN].copy()
    frame["y"] = forward_label(frame, targets["primary"], HORIZON)
    frame = add_history_features(frame, targets["primary"])

    # only rows where the energy join actually landed, else the comparison is unfair
    frame = frame.dropna(subset=["efficiency_consumed_kwh_per_km_30d"])
    stable = frame[frame.day < STABLE_END].copy()
    print(f"\njoined+stable: {len(stable):,} rows, {stable.veh.nunique()} vehicles, "
          f"{stable.day.min().date()} -> {stable.day.max().date()}, "
          f"positive rate {stable.y.mean()*100:.2f}%")
    if len(stable) < 500 or stable.y.sum() < 40:
        sys.exit("joined stable window too small to evaluate")

    CONF = ("hours_logged", "days_observed", "n_samples", "null_frac")
    ENERGY_KEYS = ("energy_", "distance_", "efficiency_", "soh_esc")
    cols = [c for c in stable.columns
            if pd.api.types.is_numeric_dtype(stable[c]) and c != "y"
            and not c.startswith(CONF)
            and stable[c].notna().mean() > 0.5 and stable[c].nunique(dropna=True) > 1]
    energy = [c for c in cols if c.startswith(ENERGY_KEYS)]
    telem = [c for c in cols if c not in energy]

    print(f"telemetry features {len(telem)} | energy features {len(energy)}\n")
    rows = [cv(stable, telem, "A. Telemetry only"),
            cv(stable, energy, "B. Energy only (esc)"),
            cv(stable, telem + energy, "C. Telemetry + energy")]
    res = pd.DataFrame(rows)
    print("=== VEHICLE-GROUPED CV, joined stable window ===")
    print(res[["model", "n_feat", "AUC", "PR-AUC", "P@10"]].to_string(index=False))
    print(f"\nenergy adds: P@10 {res.iloc[0]['_p']:.3f} -> {res.iloc[2]['_p']:.3f} "
          f"({(res.iloc[2]['_p']-res.iloc[0]['_p'])/max(res.iloc[0]['_p'],1e-9)*100:+.0f}%)")

    m = model().fit(stable[telem + energy], stable.y)
    imp = pd.Series(m.feature_importances_, index=telem + energy).sort_values(ascending=False)
    print("\n=== TOP 15 ===")
    for k, v in imp.head(15).items():
        print(f"  {v:>5}  [{'energy' if k in set(energy) else 'telem'}]  {k}")

    # --- degradation view: does efficiency worsen over time per vehicle? ---
    print("\n=== EFFICIENCY DRIFT (label-free degradation signal) ===")
    e = df.dropna(subset=["efficiency_consumed_kwh_per_km"])
    slopes = {}
    for veh, g in e.groupby("veh"):
        g = g.sort_values("day")
        if len(g) < 20:
            continue
        x = (g.day - g.day.min()).dt.days.values.astype(float)
        slopes[veh] = np.polyfit(x, g.efficiency_consumed_kwh_per_km.values, 1)[0] * 30
    s = pd.Series(slopes)
    print(f"  vehicles with >=20 days: {len(s)}")
    print(f"  kWh/km drift per 30 days: median {s.median():+.4f}  "
          f"p90 {s.quantile(.9):+.4f}  p10 {s.quantile(.1):+.4f}")
    print(f"  vehicles degrading (positive drift): {(s > 0).mean()*100:.0f}%")
    print("\n  worst 10 (fastest efficiency loss):")
    print(s.nlargest(10).round(4).to_string())
    out_path = paths.OUTPUTS / "03_efficiency_drift.csv"
    s.rename("kwh_per_km_drift_30d").to_frame().to_csv(out_path)
    print(f"\n  wrote {out_path}")


if __name__ == "__main__":
    main()
