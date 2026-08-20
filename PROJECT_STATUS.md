# Transvolt PHM — Project Status

**Fleet:** Nagpur EKA electric bus fleet, ~250 vehicles
**Purpose of this document:** a single, current answer to "where does this project actually stand" — what's built, what's live, what's been proven, and what's still open. For full technical detail (exact code, every caveat, every bug found and fixed), see `README.md`; this is the condensed status view.

---

## 1. The goal

Identify which vehicles in the fleet are at risk of an upcoming breakdown or fault, rank them so someone knows what to inspect this week, and — progressively — move beyond "this vehicle looks stressed" toward genuine prognostics: **which specific fault, and roughly when.**

---

## 2. Where the project actually stands (PHM maturity ladder)

PHM maturity is commonly described in six stages (OSA-CBM / ISO 13374). Here's an honest read of this project against that ladder, not an aspirational one:

| # | Stage | Status | What's actually there |
|---|---|---|---|
| 1 | **Data acquisition** | ✅ Done | 236M rows of raw S3 telemetry collapsed to vehicle-day features; real DTC fault codes pulled from the vehicle ECUs (2,553 records, events-summary API); real depot breakdown/downtime logs (251 incidents, 144 vehicles, hand-verified against 12 source files) |
| 2 | **Signal processing** | ✅ Done | ~44 curated features per vehicle: thermal dose (Arrhenius), cooling gradient, SOC imbalance between packs, insulation resistance, cell-voltage spread, 30-day trend slopes, and more |
| 3 | **Condition monitoring** | ✅ Done, shipped | `alarm_index.py` — the Chronic Thermal Stress Index. Weights were originally hand-set, then recalibrated (v2) against real DTC fault data via NNLS regression |
| 4 | **Diagnostics** (what's wrong *now*) | ✅ Done | Stress index cross-validated against real faults; every DTC fault code mapped to a documented precaution, blending the ECU's own stated cause with this fleet's real repair history where available |
| 5 | **Prognostics** (what's coming, *when*) | 🟡 Partial — the real frontier | **Which** fault: validated for 4 fault types, months of lead time (AUC 0.65–0.75). **When**: validated via genuine survival modelling, but only for a merged breakdown category (concordance 0.646), not fused with "which" yet |
| 6 | **Health management** (fleet-level decisions) | 🟡 Partial | `Fleet_Risk_Report.xlsx` folds ranking + real fault history + real breakdown history + survival probabilities + recommended actions into one workbook |

**In one sentence:** this went from a pure condition-monitoring ranking tool to having a real, working — if still narrow — sliver of genuine prognostics. Not a complete RUL system yet, but no longer just "high score, go look."

---

## 3. The pipeline, end to end

```
Raw data                Feature engineering        Models                          Deliverables
--------                --------------------        ------                          ------------
S3 telemetry (236M) --> vehicle_risk.py         --> alarm_index.py (v2)         --> 07_alarm_index.csv
                         (44 curated features)       (shipped stress ranking)

DTC fault codes      --> dtc_summary.py          --> dtc_validate.py             --> 09_dtc_validation.csv
(real ECU codes)                                     dtc_propensity.py          --> 10_dtc_propensity_ranking.csv
                                                       dtc_forecast.py (§9A)      --> 11_dtc_forecast_by_fault_type.csv
                                                       correlation_matrix.py (§9B)--> 16_/17_correlation_matrix*

Depot breakdown logs --> breakdown_ingest.py     --> survival_model.py (§10B)    --> 13_/14_survival_rul_*.csv
(real downtime events)   (251 incidents cleaned)

                                          all of the above -->  export_fleet_report.py (§10C)
                                                                 export_upcoming_forecast.py
                                                                       |
                                                                       v
                                                          15_Fleet_Risk_Report.xlsx  (THE action sheet)
                                                          18_Upcoming_Fault_Forecast.xlsx
```

Every output in `outputs/` is now numbered by build order (`01_` → `18_`), with the **highest number always the most recent / most-integrated result**. Re-running a script overwrites its own numbered file in place — the numbering doesn't drift.

---

## 4. What's actually live today — the deliverables

| File | What it is | Who'd open it |
|---|---|---|
| `15_Fleet_Risk_Report.xlsx` | **The primary action sheet.** 6 sheets: Read Me, Vehicle Watchlist (ranked + recommended action + urgency + real breakdown history + survival probabilities), Upcoming Fault Risk, Fault Playbook, Fault History, Breakdown History | Whoever decides what to inspect this week |
| `18_Upcoming_Fault_Forecast.xlsx` | Which-fault and what-window forecasts side by side, standalone | Anyone who wants just the forward-looking view without the full report |
| `17_Correlation_Matrix_Report.xlsx` | Every telemetry parameter vs. every validated target, colour-coded, FDR-corrected significance | Anyone auditing *why* the model flags what it flags |
| `08_PHM_Results.xlsx` | Full technical record — every analysis this project has produced, one workbook | Technical audit / handover |
| `07_alarm_index.csv` | The raw shipped ranking, 247 vehicles | Feeds every other deliverable |

---

## 5. What's been achieved — the headline results

### 5.1 The one signal that keeps proving itself

**SOC imbalance between packs (`soc_spread_p95`) is the strongest, most independently-confirmed finding in the entire project.** It was found three separate, unrelated ways:

1. **Weight recalibration** (§6.3) — fitting `alarm_index.py`'s weights against real DTC data, SOC imbalance came out as the dominant term.
2. **Forward forecasting** (§9A) — as a single *unfitted* feature, SOC imbalance from Feb–May predicts a Charging Current Alarm in Jun–Aug with **AUC 0.748**, months ahead, zero overlap between feature and target windows.
3. **FDR-corrected correlation** (§9B) — of ~44 parameters tested against 7 different targets (308 tests total, corrected for multiple comparisons), SOC imbalance is the *only* feature that survives correction against three separate fault types.

Three independent methods, same answer. That's about as solid as a finding gets in this project.

### 5.2 Which fault is coming — `dtc_forecast.py` (§9A)

Features from Feb 5 – May 29 2026 (strictly before any DTC data exists) forecasting whether each fault family occurs at all in the Jun–Aug DTC window:

| Fault family | Base rate | Best baseline (unfitted) | LightGBM | Verdict |
|---|---|---|---|---|
| **Charging Current Alarm** (dominant Critical DTC) | 30.6% | SOC imbalance: **AUC 0.748** | 0.624 | **Forecastable, months ahead** |
| Any Critical-severity fault | 38.9% | SOC imbalance: 0.691 | 0.633 | Forecastable |
| Any BMS fault | 43.2% | SOC imbalance: 0.652 | 0.608 | Forecastable |
| Cell balance alarm | 10.5% | LightGBM: 0.683 | — | Forecastable, but n=24 positives — treat cautiously |
| Any VCU/CAN-bus fault | 28.8% | ~0.51 (chance) | 0.419 | **Not forecastable** — genuine negative result |

Simple unfitted baselines beat LightGBM on every target with enough data to trust — the same pattern that holds everywhere else in this project.

**Why VCU/CAN faults don't forecast:** wiring damage, connector corrosion, chafing — physical/mechanical events, not a slow degradation process visible in electrical or thermal telemetry. A useful negative result: don't expect a telemetry warning system to catch this failure mode; physical inspection has to.

### 5.3 When it's coming — `survival_model.py` (§10B)

The first genuine time-to-event (RUL-style) modelling in the project, using real breakdown timestamps as the event and Kaplan-Meier / Cox PH / Random Survival Forest from `scikit-survival`.

| Event definition | Events / vehicles | Best concordance | Verdict |
|---|---|---|---|
| **Any breakdown** (incl. tyre, accident, steering) | 52 / 92 | 0.534 (Cox PH) | **Negative.** Telemetry can't see a tyre puncture coming; mixing it in destroys the signal for what it *can* see |
| **Telemetry-relevant** (HV/Battery + AC/Cooling + Electrical/ITMS) | 23 / 92 | **0.646 (Random Survival Forest)** | **First positive survival result in the project** |
| HV/Battery only | 9 / 92 | 0.600 (unfitted physics, no CV) | Too few events — reported as inconclusive, not forced |
| AC/Cooling only (exploratory) | 5 / 92 | 0.636 (no CV) | Too few events to trust at all |
| Electrical/ITMS only (exploratory) | 14 / 92 | 0.462 (no CV) | Below chance, still one event short of the CV gate |

**The finding that matters most operationally:** restricting the event definition to what telemetry can plausibly see turns a negative result (0.534) into a real one (0.646). *Which* target you ask a model to hit matters as much as the model itself — the same lesson §9A found independently.

**Why "which fault + what window" isn't fused into one estimate yet:** tested directly (splitting the survival model per individual fault category), and every split falls below the 15-event threshold needed for a trustworthy cross-validated estimate. This is a sample-size wall, quantitatively confirmed — not a modelling problem waiting on a better algorithm.

### 5.4 Every parameter vs. every target — `correlation_matrix.py` (§9B)

Spearman correlation, all ~44 parameters × all 7 established targets (308 tests), Benjamini-Hochberg FDR correction applied within each target so weak targets can't be swamped by strong ones' false positives.

| Target | Significant parameters (p_fdr < 0.05) | n |
|---|---|---|
| Charging Current Alarm | `soc_spread_p95_mean` (ρ=+0.40), `soc_spread_p95_p95` (ρ=+0.35) | 229 |
| Any Critical-severity fault | `soc_spread_p95_mean` (ρ=+0.32), `soc_spread_p95_p95` (ρ=+0.31) | 229 |
| Any BMS fault | `soc_spread_p95_p95` (ρ=+0.27), `soc_spread_p95_mean` (ρ=+0.26) | 229 |
| Cell balance alarm | `soh_min_slope30` — worsening SOH *trend* (ρ=+0.27) | 228 |
| Any VCU/CAN-bus fault | *(none)* | 229 |
| Survival event (telemetry-relevant breakdown) | *(none)* | 91 |
| Days-to-breakdown among 23 events | *(none)* | 23 |

`soh_min_slope30` (a *worsening trend* in state-of-health, not the level) is a second, smaller, independent signal specific to cell-balance faults — distinct from the SOC-imbalance signal.

### 5.5 Real breakdown data — `breakdown_ingest.py` (§10A)

The first genuine event/downtime data in the project, consolidated from 12 depot Excel files (Khapri, Wathoda, Lakadganj):

- **251 incident rows, 144 vehicles**, date range 2026-03-02 to 2026-07-31
- Two real data-quality bugs found and fixed: an 18-row copy-paste duplicate between the April Wathoda and Lakadganj files, and one stray 2025 date that should've been 2026
- Fault categories normalized from ~40 raw free-text spellings down to 9 clean categories: Electrical/ITMS (63), AC/Cooling (54), Other/Unclassified (70), HV/Battery (20), Brake (18), Accident/Body damage (15), Steering/Suspension (7), Tyre (2), Air/Pneumatic (1)
- 124 of 251 rows have a computable downtime duration; median downtime 1.0 hour

### 5.6 Fleet Risk Report integration (§10C)

`export_fleet_report.py`'s Vehicle Watchlist now carries, alongside the DTC-based risk score:

- **Real breakdown counts, days since last breakdown, total downtime** — merged straight from the depot log
- **Survival-model probabilities** (P within 30d/90d, median days to breakdown) for the 92 vehicles with enough pre-origin telemetry
- **Ground-truth urgency bump:** a real breakdown logged within the last 14 days now pushes that vehicle's urgency to at least "Inspect this week" — a real breakdown outranks a stale telemetry inference. 17 vehicles picked up this bump on current data.
- A new **Breakdown History** sheet, mirroring the existing Fault History sheet, since a DTC fault-code history and a physical-breakdown history are genuinely different records (most mechanical faults — tyre punctures, steering jams — have no DTC at all).

---

## 6. What was tried and didn't work (kept, not hidden)

Honest negative results, worth keeping on record so nobody re-tries them without reason:

- **Maintenance-ticket data as a prediction target** (early project phase) — six different feature sets landed on the same predictive ceiling regardless of richness. The constraint was the label (sparse, biased, reporting collapsed in July), not the model. Effort moved to the DTC target instead, where there was room to move.
- **Efficiency/energy drift as a degradation signal** — turned out to be seasonally confounded, not a real ageing signal.
- **"Any breakdown" as the survival event definition** — concordance 0.534, indistinguishable from chance, because it mixed in fault types telemetry has no way of seeing.
- **A loose DTC-window cross-check** (early pass) — looked like 48.5% confirmation until a random-shuffle baseline showed 51.8% by chance alone, exposed by a near-ubiquitous DTC code inflating any loose match. Caught before being reported as a finding.

---

## 7. What's pending — prioritised

1. **Field validation — the single highest-leverage item, never actually executed.** Give the depot the top-10 of the survival RUL list + top-20 of `alarm_index.csv` + 10 random controls, **blind**, and record what's actually found. Every "inconclusive" result in this project is inconclusive because of sample size — this is the fastest way to grow it, not just wait for it.
2. **More months of breakdown data.** The real, repeated constraint behind almost every caveat above: 23 events for the best survival result, 5–14 for anything split by individual fault type.
3. **Per-fault-type survival**, once each category's event count clears ~15–20 (Electrical/ITMS at 14 events is closest).
4. **Fix SOC zero-inflation ranking** in `alarm_index.py` — 93.5% of vehicles read exactly zero on what is now the dominant weight, so percentile ranking is closer to binary than graded below the top few vehicles.
5. **Investigate the 98%-of-fleet motor overheat DTC (code 90.91)** — either a genuine widespread MCU/motor issue or a miscalibrated trigger threshold. Flagged, not yet looked into.
6. **Open data asks:**
   - Pack serial numbers — 100% null; packs can swap between vehicles undetected, so pack-level lifecycle tracking is currently impossible
   - Transmitted telemetry resolution (0.1V pack / 1mV cell / 0.1°C) — a telematics config change, not a hardware limit; gates any electrochemical modelling
   - Confirm DTC retention/re-pull behaviour periodically — the earliest available day has moved between sessions, and the rolling-window vs. hard-start-date behaviour isn't yet established
7. **Extend the aggregate DTC-propensity result** with bootstrap confidence intervals and repeat across 3–4 feature/target window splits — currently validated on one window, which is one data point.

---

## 8. Bottom line

The project moved from *"which vehicles look stressed"* to *"which specific fault is statistically likely coming, months ahead, on the strongest and most independently-confirmed signal in the project — and, for one merged category, roughly what time window."* That's a real, working, if still narrow, prognostics capability — not a complete RUL system.

What stands between here and a fuller system is no longer modelling technique. Every model choice in this project has been tested against a baseline, a random-shuffle check, or an FDR correction before being trusted. What's actually binding every remaining "inconclusive" result is sample size — specifically, more months of the real breakdown log now finally in hand, and the field validation that was always the fastest way to grow it.
