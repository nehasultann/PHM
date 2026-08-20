"""
Does the cooling / insulation / contactor data actually add predictive value
over the Phase 1 thermal-only feature set?

Same protocol as Phase 1, deliberately unchanged so the comparison is clean:
  * chronological splits, never random -- consecutive vehicle-days are near
    identical and a random split leaks;
  * vehicle-grouped CV confined to the stable pre-July period, because human
    ticket reporting collapsed in July and any window whose forward horizon
    reaches it is scored against a different labelling process;
  * uptime confounds excluded -- hours_logged scores AUC 0.43 standalone;
  * the physics baseline (Arrhenius thermal dose) is the bar to beat, and the
    incumbent threshold rules (~19.8% precision at 24 alarms/week) is the bar
    above that.

The only thing that changes here is the feature set.

    python phase2_eval.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

import paths
from phm_labels import (load_interventions, event_sets, forward_label,
                        add_history_features, incumbent_baseline)

FEATURE_TABLE = paths.DATA_PROCESSED / "daily_features_s3.parquet"
HORIZON = 14
RANDOM_STATE = 42
STABLE_END = pd.Timestamp("2026-07-01")     # July ticketing regime change
BURN_IN_DAYS = 30

# Feature-group prefixes. PHASE1 is everything the local 33-column extract could
# produce; NEW is what only the S3 50-column source carries.
PHASE1_KEYS = ("tmax", "tgrad", "tpack_spread", "soc_spread", "cell_delta",
               "soh_min", "arr_dose", "min_t41", "min_t45", "min_cd05",
               "min_soc10", "cur_abs", "ah_", "min_charging", "min_resting")
NEW_KEYS = ("coolant", "dt_per_amp", "pack_over_coolant", "insulation",
            "contactor", "hvil", "nocool", "min_load")
CONFOUND_KEYS = ("hours_logged", "days_observed", "n_samples", "null_frac")


def rolling(df: pd.DataFrame, windows=(7, 30)) -> pd.DataFrame:
    """Trailing-window means per vehicle. Strictly backward-looking."""
    skip = {"veh", "day"}
    cols = [c for c in df.columns
            if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for veh, g in df.groupby("veh", sort=False):
        g = g.sort_values("day").set_index("day")
        acc = pd.DataFrame(index=g.index)
        acc["veh"] = veh
        for w in windows:
            r = g[cols].rolling(f"{w}D").mean()
            acc = acc.join(r.add_suffix(f"_{w}d"))
        for c in cols:
            acc[f"{c}_trend"] = acc[f"{c}_{windows[0]}d"] - acc[f"{c}_{windows[-1]}d"]
        acc["days_observed"] = np.arange(1, len(g) + 1)
        out.append(acc.reset_index())
    return df.merge(pd.concat(out, ignore_index=True), on=["veh", "day"], how="left")


def fleet_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Same-day z-score against the fleet: the stand-in for ambient temperature."""
    cols = [c for c in df.columns if c.endswith("_30d")]
    out = df.copy()
    for c in cols:
        g = out.groupby("day")[c]
        out[f"{c}_z"] = (out[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return out


def select(cols, keys) -> list[str]:
    return [c for c in cols
            if any(c.startswith(k) or f"_{k}" in c for k in keys)
            and not any(c.startswith(x) for x in CONFOUND_KEYS)]


def model():
    return lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=RANDOM_STATE, verbose=-1)


def precision_at_k(df, score, k=10) -> float:
    d = df.assign(_s=np.asarray(score))
    d["_w"] = d.day.dt.to_period("W")
    hits = tot = 0
    for _, g in d.groupby("_w"):
        sel = g.sort_values("_s", ascending=False).drop_duplicates("veh").head(k)
        hits += sel.y.sum()
        tot += len(sel)
    return hits / tot if tot else np.nan


def grouped_cv(frame, feats, label):
    aucs, precs, aps = [], [], []
    for tr_i, te_i in GroupKFold(n_splits=5).split(frame[feats], frame.y, groups=frame.veh):
        tr, te = frame.iloc[tr_i], frame.iloc[te_i]
        if te.y.nunique() < 2:
            continue
        m = model().fit(tr[feats], tr.y)
        p = m.predict_proba(te[feats])[:, 1]
        aucs.append(roc_auc_score(te.y, p))
        aps.append(average_precision_score(te.y, p))
        precs.append(precision_at_k(te, p))
    return {"model": label, "n_features": len(feats),
            "AUC": f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}",
            "PR-AUC": f"{np.mean(aps):.3f}",
            "P@10": f"{np.mean(precs):.3f} ± {np.std(precs):.3f}",
            "_p": np.mean(precs), "_auc": np.mean(aucs)}


def main() -> None:
    try:
        daily = pd.read_parquet(FEATURE_TABLE)
    except FileNotFoundError:
        sys.exit(f"{FEATURE_TABLE} not found -- run `python s3_features.py` first")

    daily["day"] = pd.to_datetime(daily["day"])
    print(f"feature table : {len(daily):,} vehicle-days, {daily.veh.nunique()} vehicles, "
          f"{daily.day.min().date()} -> {daily.day.max().date()}")

    feats = fleet_relative(rolling(daily))
    print(f"engineered    : {len(feats.columns)} columns")

    csv, auto = load_interventions()
    fleet = set(feats.veh.unique())
    targets = event_sets(csv, fleet)

    frame = feats[feats.days_observed >= BURN_IN_DAYS].copy()
    frame["y"] = forward_label(frame, targets["primary"], HORIZON)
    frame = add_history_features(frame, targets["primary"])
    stable = frame[frame.day < STABLE_END].copy()
    print(f"stable period : {len(stable):,} rows, positive rate {stable.y.mean()*100:.2f}%\n")

    cols = [c for c in stable.columns
            if pd.api.types.is_numeric_dtype(stable[c]) and c != "y"
            and stable[c].notna().mean() > 0.5 and stable[c].nunique(dropna=True) > 1]

    p1 = select(cols, PHASE1_KEYS)
    new = select(cols, NEW_KEYS)
    both = sorted(set(p1) | set(new))
    print(f"Phase-1 features : {len(p1)}")
    print(f"S3-only features : {len(new)}")
    print(f"combined         : {len(both)}\n")

    rows = [
        grouped_cv(stable, p1, "A. Phase 1 features only (thermal/imbalance)"),
        grouped_cv(stable, new, "B. S3-only features (cooling/insulation/contactor)"),
        grouped_cv(stable, both, "C. Combined"),
    ]

    # physics baseline, unfitted
    sb = stable["arr_dose_rate_30d"].replace([np.inf, -np.inf], np.nan)
    sb = sb.fillna(sb.median())
    pb = [precision_at_k(stable.iloc[te], sb.iloc[te])
          for _, te in GroupKFold(5).split(stable, stable.y, groups=stable.veh)]
    rows.append({"model": "D. Physics baseline (Arrhenius dose)", "n_features": 1,
                 "AUC": f"{roc_auc_score(stable.y, sb):.3f}", "PR-AUC": "-",
                 "P@10": f"{np.mean(pb):.3f} ± {np.std(pb):.3f}",
                 "_p": np.mean(pb), "_auc": roc_auc_score(stable.y, sb)})

    res = pd.DataFrame(rows)
    print("=== VEHICLE-GROUPED CV, stable period (pre-July) ===")
    print(res[["model", "n_features", "AUC", "PR-AUC", "P@10"]].to_string(index=False))

    inc = incumbent_baseline(auto, fleet)
    idx = {v: np.sort(g.day.values) for v, g in targets["primary"].groupby("veh")}
    hit = sum(1 for v, d in zip(inc.veh.values, inc.day.values)
              if idx.get(v) is not None
              and ((idx[v] > d) & (idx[v] <= d + np.timedelta64(HORIZON, "D"))).any())
    print(f"\nE. Incumbent threshold rules : {hit/len(inc):.3f} precision "
          f"at {len(inc)/max((inc.day.max()-inc.day.min()).days,1)*7:.0f} alarms/week")

    a, c = res.iloc[0]["_p"], res.iloc[2]["_p"]
    print(f"\nDoes the S3 data help?  P@10 {a:.3f} -> {c:.3f} "
          f"({(c-a)/max(a,1e-9)*100:+.0f}%)")
    print("Beats incumbent?       ", "YES" if c > hit/len(inc) else "NO")

    m = model().fit(stable[both], stable.y)
    imp = pd.Series(m.feature_importances_, index=both).sort_values(ascending=False)
    print("\n=== TOP 20 FEATURES (combined model) ===")
    for k, v in imp.head(20).items():
        tag = "S3-only" if k in set(new) else "phase1"
        print(f"  {v:>5}  [{tag}]  {k}")

    share = imp[imp.index.isin(new)].sum() / imp.sum() * 100
    print(f"\nS3-only features carry {share:.0f}% of total split gain "
          f"({len(new)}/{len(both)} = {len(new)/len(both)*100:.0f}% of features)")


if __name__ == "__main__":
    main()
