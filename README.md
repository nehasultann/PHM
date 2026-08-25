# Battery PHM — Nagpur EKA Fleet

Prognostics and Health Management for ~250 electric buses operating out of
Nagpur (Khapri, Wathoda, Lakadganj depots).

**End goal:** predict which vehicles are at risk of an upcoming breakdown or
fault, early enough that maintenance can act before it happens — not just
react to a ticket after the fact.

**Status:** three ground-truth sources have now been cross-referenced —
telemetry, maintenance tickets, and real vehicle-raised DTC fault codes. The
DTC channel is the first label in this project that is **independent of both
our own features and the human ticket-reporting process**, and it changes two
things: it validates the shipped index against real ECU faults, and it is the
first target where a learned model has clearly beaten a physics baseline. See
§7–§9.

Most recently, the project gained its first **non-battery** telemetry source —
raw motor/MCU signals (`mcu_features.py`) — and a **retrospective precursor
study** (`dtc_precursor.py`) asking what BMS and MCU telemetry look like in
the days immediately before a DTC fires, using each vehicle as its own
control. This is explicitly not a forecasting result (see §9C) but it
corroborates the thermal-residual finding (§6.1) from a fully independent
method, and it opens up the fleet's single largest fault category — motor
overheat, 63% of every DTC ever raised — to analysis for the first time. See
§9C.

---

## 1. TL;DR

| Question | Answer |
|---|---|
| Can we predict *when* a vehicle breaks down? | **No.** No run-to-failure data exists — median maintenance downtime is 1 hour, only 13 tickets exceed 4 hours. A predicted date would be fiction. |
| Can we rank vehicles by breakdown **propensity**? | **Yes.** Two independent rankings now exist and agree directionally: a physics stress index (§6) and, new this session, a model trained on real DTC fault counts (§9). |
| Is there real ground truth now? | **Yes — DTCs.** 2,553 real fault records, 249 vehicles, 2.5 months, raised by the vehicle's own ECU. Not derived from our telemetry, not dependent on a human filing a ticket. |
| Does the shipped stress index hold up against DTCs? | **Yes, moderately.** Spearman 0.32 (p=3e-7) against weighted real fault burden — the first non-circular validation in the project. |
| Has ML ever beaten a simple baseline? | **Once — this session.** Predicting real DTC burden from prior telemetry: LightGBM ρ=0.28 (p=2e-5) vs. physics ρ=0.10 (not significant). Every other target (tickets, our own alarm rules) was won by a baseline. |
| What's the current top constraint? | Measurement resolution (1 V / 1 °C quantisation) and DTC history depth (data exists from **2026-05-30** onward only). |

---

## 2. Repository layout

```
phm2/
├── README.md                  you are here
├── requirements.txt
├── src/                        all pipeline and model code (flat — see note below)
│   ├── paths.py                 central path resolution, import this first
│   ├── s3_ingest.py              S3 bucket inventory + schema discovery
│   ├── s3_features.py            PRIMARY: 236M telemetry rows -> vehicle-day features
│   ├── esc_ingest.py             energy / distance / efficiency (voltrack_jobs.esc)
│   ├── dtc_summary.py            PRIMARY: real DTC fault ingestion (events-summary API)
│   ├── dtc_validate.py           cross-validates the stress index against DTCs
│   ├── dtc_propensity.py         forward model: telemetry -> future real DTC burden (aggregate)
│   ├── dtc_forecast.py           forward model: telemetry -> WHICH specific fault type (§9A);
│   │                              + MCU/pack-asymmetry candidates, isotonic calibration (§9D)
│   ├── correlation_matrix.py     every telemetry param vs. every upcoming target, FDR-corrected (§9B)
│   ├── breakdown_ingest.py       consolidates 12 depot breakdown logs (§10A)
│   ├── survival_model.py         REAL RUL: Kaplan-Meier / Cox PH / Random Survival Forest (§10B);
│   │                              + second event stream, first Critical DTC (§10D)
│   ├── mcu_features.py           NEW: motor/controller telemetry -> vehicle-day features (§4.5)
│   ├── dtc_precursor.py          NEW: retrospective pre-fault signature study, BMS+MCU (§9C)
│   ├── dtc_extract.py            legacy raw-event DTC puller — kept, rarely useful (§8)
│   ├── phm_features.py           legacy local-extract feature builder (superseded by s3_features.py)
│   ├── phm_labels.py             maintenance-ticket label construction, censoring-safe
│   ├── phase2_eval.py            does cooling/insulation data help predict tickets? (no)
│   ├── phase2_energy.py          does energy data help predict tickets? (marginal)
│   ├── vehicle_risk.py           vehicle-level propensity vs. tickets; shared feature builder
│   ├── alarm_propensity.py       forward alarm-burden validation; persistence baseline
│   ├── alarm_index.py            THE SHIPPED MODEL — Chronic Thermal Stress Index (v2 weights)
│   ├── recalibrate_weights.py    fits alarm_index.py's weights against real DTC data
│   ├── export_excel.py           compiles every outputs/*.csv into one workbook
│   ├── export_fleet_report.py    THE ACTION SHEET — 15_Fleet_Risk_Report.xlsx (§10C)
│   └── export_upcoming_forecast.py  which fault + what window, side by side (§9B)
├── notebooks/
│   └── phase1_health_index.ipynb  the audited Phase 1 notebook, executed with outputs
├── tests/                        NEW: 39 invariant tests (run order, DAG integrity,
│   │                              leakage boundaries, ingest sentinels) — see
│   │                              PROJECT_STATUS.md §0 for the full picture. Includes
│   └── test_mcu_tenant_isolation.py  locks down mcu_features.py's vendor/spv filter (§4.5)
├── data/
│   ├── raw/                     source exports as received
│   │   ├── BatteryInterventionLog-2026-08-05.csv
│   │   ├── battery_intervention_mapped.xlsx
│   │   ├── s3_inventory.csv
│   │   └── breakdown_logs/       12 depot Excel files, Khapri+Wathoda+Lakadganj (§10A)
│   ├── processed/                engineered feature tables — pipeline outputs
│   │   ├── daily_features_s3.parquet   (primary, 32,914 vehicle-days, 47 cols --
│   │   │                                 includes soc_dev_{a,b,c}_mean, §9D)
│   │   ├── daily_features.parquet      (legacy, local-extract equivalent)
│   │   ├── esc_daily.parquet
│   │   ├── ambient_nagpur.csv
│   │   ├── dtc_summary.csv             (real DTC faults, 2,553 rows, §4.4)
│   │   ├── breakdown_events.csv        (REAL breakdown events, 251 rows, §10A)
│   │   └── mcu_daily_features.parquet  (NEW: motor/MCU features, 37,245 vehicle-days, §4.5)
│   └── cache/                    per-day / per-object ingest caches (safe to delete, will rebuild)
├── outputs/                      MODEL RESULTS — numbered in build order; the
│   │                              HIGHEST number is always the most recent /
│   │                              most-integrated result. Re-running a script
│   │                              overwrites its own numbered file in place.
│   ├── 01_phase1_worklist.csv          earliest, notebook-era top-20 worklist
│   ├── 02_phase1_stale_vehicles.csv    notebook-era stale-telemetry list
│   ├── 03_efficiency_drift.csv         energy/efficiency drift (seasonal, §10.4)
│   ├── 04_vehicle_risk_ranking.csv     vehicle-level propensity vs. tickets
│   ├── 05_alarm_propensity_ranking.csv forward alarm-burden validation
│   ├── 06_thermal_residual_ranking.csv thermal-residual ranking
│   ├── 07_alarm_index.csv              THE SHIPPED DELIVERABLE: 247 vehicles, ranked, with reasons
│   ├── 08_PHM_Results.xlsx             full technical record, one workbook per analysis
│   ├── 09_dtc_validation.csv           stress index vs. real DTC faults, per vehicle
│   ├── 10_dtc_propensity_ranking.csv   forward DTC-burden model, per vehicle
│   ├── 11_dtc_forecast_by_fault_type.csv  per-vehicle risk of EACH forecastable fault (§9A),
│   │                                       raw + calibrated scores, MCU/pack-asym features (§9D)
│   ├── 12_breakdown_ingest_qc.csv      per-file ingest QC report (§10A)
│   ├── 13_survival_rul_any_breakdown_*.csv        negative-result RUL config (§10B)
│   ├── 14_survival_rul_telemetry_relevant_*.csv   REAL RUL, best/validated config (§10B)
│   ├── 15_Fleet_Risk_Report.xlsx       ACTION SHEET — ranked vehicles + what to do,
│   │                                   real breakdown history + survival RUL (§10C)
│   ├── 16_correlation_matrix.csv       every param x every target, FDR-corrected (§9B)
│   ├── 17_Correlation_Matrix_Report.xlsx  Excel version of the correlation grid (§9B)
│   ├── 18_Upcoming_Fault_Forecast.xlsx    which-fault + what-window, side by side (§9B)
│   ├── 24_dtc_precursor_signature.csv     NEW: retrospective pre-fault signatures, BMS+MCU
│   │                                      (§9C) — NOT a forecast, NOT wired into the report
│   └── 25_survival_rul_critical_dtc_*.csv NEW: second, denser RUL event stream (§10D) --
│                                          NOT yet wired into the Fleet Risk Report
├── telemetry_raw_parquet/        legacy local raw extract (10k+ files, left at repo
│                                  root — not worth an OneDrive re-sync to relocate)
└── venv/
```

**Why `src/` is flat, not nested by pipeline stage.** Every script here imports
several others directly (`from phm_labels import ...`, `import vehicle_risk as
vr`). A deep `ingest/`, `features/`, `models/` split would require turning this
into a proper installable package and rewriting every cross-import. Flat keeps
every `from X import Y` working with zero changes, at the cost of one
less-organised directory. `paths.py` is the actual organisational device: every
script resolves its data locations through it, so the *data* layout is clean
even though the *code* layout is a single directory.

**`paths.py` matters more than it looks.** It resolves every path from its own
file location (`Path(__file__).resolve().parent.parent`), not from the current
working directory. That means every script here runs correctly whether invoked
as `python src/alarm_index.py` from the repo root, `python alarm_index.py` from
inside `src/`, or from a notebook after a `sys.path` fixup (see the first cell
of `phase1_health_index.ipynb`). Read it once; every other script depends on it.

---

## 3. Quickstart

```bash
pip install -r requirements.txt
aws configure          # region ap-south-1; needs s3:ListBucket + s3:GetObject
                        # on transvolt-mvp-bucket-ap-south-1 and tmpl-voltrack-jobs
export TRANSVOLT_WEBHOOK_TOKEN=...      # for DTC ingestion; never hardcode it
```

```bash
cd src

# --- build the feature tables (skippable if data/processed/ already has them) ---
python s3_ingest.py --download                 # bucket inventory + schema probe
python s3_features.py --workers 8               # -> data/processed/daily_features_s3.parquet
python esc_ingest.py                             # -> data/processed/esc_daily.parquet
python dtc_summary.py --start 2026-05-30         # -> data/processed/dtc_summary.csv

# --- the shipped deliverable ---
python alarm_index.py --window 30                # -> outputs/07_alarm_index.csv

# --- validation against real fault data ---
python dtc_validate.py                            # -> outputs/09_dtc_validation.csv
python recalibrate_weights.py                      # refits alarm_index.py's weights (already applied)
python dtc_propensity.py                          # -> outputs/10_dtc_propensity_ranking.csv
python dtc_forecast.py                             # -> outputs/11_dtc_forecast_by_fault_type.csv
python breakdown_ingest.py                         # -> data/processed/breakdown_events.csv
python survival_model.py                           # -> outputs/13_/14_survival_rul_*.csv (needs scikit-survival)
python correlation_matrix.py                       # -> outputs/16_correlation_matrix.csv, 17_Correlation_Matrix_Report.xlsx

# --- NEW: motor/MCU telemetry + the retrospective precursor study (§4.5, §9C) ---
python mcu_features.py --workers 8                  # -> data/processed/mcu_daily_features.parquet
python dtc_summary.py --chunk-days 1 --out ../data/processed/dtc_summary_daily.csv  # day-level DTC, required by dtc_precursor.py
python dtc_precursor.py                             # -> outputs/24_dtc_precursor_signature.csv

# --- the action sheet, folding everything above into one workbook ---
python export_fleet_report.py                      # -> outputs/15_Fleet_Risk_Report.xlsx
python export_upcoming_forecast.py                  # -> outputs/18_Upcoming_Fault_Forecast.xlsx

# --- everything else that was tried, for the record ---
python vehicle_risk.py
python alarm_propensity.py
python thermal_residual.py
python phase2_eval.py
python phase2_energy.py
```

---

## 4. Data sources

### 4.1 Raw telemetry

| Source | Objects | Size | Window | Columns |
|---|---|---|---|---|
| `telemetry_raw_parquet/` (local, legacy) | 10,349 files | 2.40 GB | 2026-02-02 → 07-20 | 33 |
| `s3://transvolt-mvp-bucket-ap-south-1/eka_raw_parsed_bms/` | 5,449 objects | 7.67 GB | 2026-02-05 → 08-03 | **50** |

The S3 version is a strict superset — 17 extra columns covering coolant
temperature (in/out per pack), insulation resistance per pack, main contactor
status per pack, charger-side current/voltage, and the HV interlock status.
5-second cadence, three independent battery packs (A/B/C) per vehicle,
positive current = charging (confirmed against `charging_status`).

### 4.2 Energy / distance

`voltrack_jobs.esc` → `s3://tmpl-voltrack-jobs/warehouse/esc/`. Nagpur slice:
**22,895 vehicle-days, 250 vehicles, 2026-05-01 → 08-09**. Carries
`energy_consumed_kwh`, `distance_km` (88% odometer-sourced), an `efficiency_consumed_kwh_per_km`
that turned out to be seasonally confounded (§10.4), and an upstream
`is_outlier` QC flag that is respected wherever this table is used.
`silver/round_trip_efficiency` is deliberately **not** used — its cycle
calculations are incomplete.

### 4.3 Maintenance tickets — the old label

| File | Rows | Nature |
|---|---|---|
| `BatteryInterventionLog-2026-08-05.csv` | 494 | Human-triaged, rich RCA fields |
| `battery_intervention_mapped.xlsx` | 718 | DB export; 541 rows unique to it are **machine-generated** |

Two exports of the same underlying table. On 177 shared `issue_id`s they agree
100% on vehicle, alarm type, severity, and date. The 541 XLSX-only rows are
output of the *same threshold rules* that run on our telemetry (`observation`
field literally states "175.2 min above threshold") — they are used only as
an incumbent baseline to beat, never as a training target. Full detail in §10.

**This label's problems, briefly:** only ~7% of tickets are genuine equipment
failures (rest are `process_gap`/`human_error`); human reporting collapsed in
July 2026 (182 → 128 → 75 tickets, machine-generated rose 0 → 0 → 59); and
`cause.notna()` — an earlier filter used to mean "human-confirmed" — turned out
to both censor recent tickets *and* admit 21 machine-written rows anyway. Full
post-mortem in §10.2.

### 4.4 DTC fault codes — the new, real label

This is the important addition from this session. Two API endpoints exist and
they are **not** equally usable:

**`/api/events`** (raw) — one row per individual fault occurrence. A
persistent fault re-fires every ~7 seconds, so a single chatty day is tens of
thousands of rows. Measured server-side cost: ~10–12s **per 300-row page**,
regardless of payload — the bottleneck is the server, not our request pacing.
Pulling history exhaustively this way would take hours and any time-boxed pull
has to be reported as a partial sample. `dtc_extract.py` implements this
properly (day-chunking, coverage verification, honest "SAMPLED" flagging) but
is now a fallback, not the primary path.

**`/api/events-summary`** (found this session) — pre-aggregates server-side:
one row per `(vehicle, dtc_code)` combination within the requested window,
with `first_occurrence`/`last_occurrence` already collapsed. A full day is
~130–250 rows instead of tens of thousands. Request cost is a near-constant
**~30 seconds regardless of window width** — 1 day, 4 days, and 3 weeks all
measured 30–31s; a single ~2.5-month request timed out at 90s, so there is a
practical limit, just not one proportional to range the way the raw endpoint's
page count is. `dtc_summary.py` uses this, chunked at 20 days for margin.

**Retention.** Verified this session by direct single-day probes (the cheap,
correct way to test this — a wide multi-month range returns the newest data
first regardless of how far back `start_date` reaches, which is what produced
a misleading "no data" reading in an earlier session). Confirmed boundary:
**zero data before 2026-05-29, dense data from 2026-05-30 onward.** This is
later than telemetry (Feb 5) and later than most maintenance tickets (Apr
onward) — DTC history does not yet cover the full observation window, and it
is unclear whether retention is a rolling window or a hard start date. Re-probe
periodically.

**What was pulled:** full range 2026-05-30 → 2026-08-11, 4 chunks of ~20 days,
~2.5 minutes total.

| | |
|---|---|
| Rows | **2,553** |
| Vehicles | **249** of 250 |
| Distinct DTC codes | 23 |
| Systems | HVAC, MCU, BMS, VCU |

By system:

| System | Rows | Vehicles |
|---|---|---|
| HVAC | 1,288 | 246 |
| MCU | 860 | 244 |
| BMS | 291 | 106 |
| VCU | 114 | 71 |

Top codes:

| Code | Description | System / subsystem | Severity | Rows | Vehicles |
|---|---|---|---|---|---|
| 90.91 | Overheat machine | MCU / Motor | High | **860** | **244 (98% of fleet)** |
| 99.95 | Pump Communication Fault | HVAC / Coolant Pump | Medium | 534 | 223 |
| 95.94 | Bus Under Voltage (HV) | HVAC / Power Supply | Medium | 476 | 158 |
| 99.93 | Compressor Fault | HVAC / Compressor | Medium | 271 | 88 |
| 93.98 | Charging Current Alarm | BMS / Pack A – Charging | **Critical** | 175 | 71 |
| 77.97 | High temperature Alarm | BMS / Pack C – Thermal | **Critical** | 27 | 22 |
| 81.91 / 91.91 / 71.91 | Contactor adhesion fault | BMS / Pack B, A, C – Contactor | **Critical** | 12 | 12 |
| 81.98 / 91.98 | Pre-charging alarm | BMS / Pack B, A – Precharge | **Critical** | 15 | 15 |
| 71.87 / 91.87 / 81.87 | Battery balance alarm | BMS / Pack C, A, B – Cell Balancing | High | 38 | 26 |

Two things worth flagging immediately:

- **Motor overheat (90.91) touches 98% of the fleet** — far more widespread
  than anything in the maintenance-ticket log, and not a code we had any
  visibility into before. It was invisible to every prior analysis in this
  project, all of which focused on the battery pack.
- **BMS carries real per-pack fault attribution** — contactor adhesion,
  precharge failure, pack-specific thermal, cell balancing, all labelled by
  pack (A/B/C). This is finer-grained than anything the maintenance log ever
  carried, and several of these codes (contactor adhesion, precharge, pack
  overvoltage) are about as close to "this pack is genuinely failing" as any
  signal in this project.

**Granularity caveat.** `first_occurrence`/`last_occurrence` are the min/max
timestamp of matching events **within the requested chunk** — if a fault fires,
clears, and refires three times inside one 20-day chunk, this appears as ONE
row spanning the full range, not three episodes. Chunk width is a real
methodological choice: current 20-day chunking under-counts distinct episodes
and overstates individual episode duration. Fine for the system/code-level
distribution analysis and the vehicle-level burden scoring done here; a
duration-sensitive analysis should re-pull at daily granularity for the
specific vehicles/codes of interest.

---

### 4.5 Motor/MCU telemetry — the first non-battery data source

Every model up to this point saw the battery pack only. Added this session:
`mcu_features.py` reads raw motor-controller telemetry and turns it into the
same vehicle-day shape `s3_features.py` already produces for the pack.

**Source:**
`s3://tmpl-telemetry-warehouse/warehouse/unified.db/mcu_raw_parsed/data/`,
restricted to `vendor=eka/spv=NAGPUR` — 195 objects, 1.42 GB, 2026-02-09 →
08-23. **This bucket is shared with other customers** — `intangles/ULTRATECH`
and `eka/MBMT`+`UMT` sit under the identical `mcu_raw_parsed/data/` prefix —
so the vendor/spv filter is safety-critical, not cosmetic. A listing bug here
wouldn't fail loudly; it would silently pull another company's fleet
telemetry into this project. `tests/test_mcu_tenant_isolation.py` locks the
filter down against the exact key shapes observed in the real bucket.

**Fields:** `motor_speed` (signed — negative values are reverse/regen
rotation, kept as-is), `mcu_temperature` / `motor_temperature` (°C),
`instantaneous_power` (signed — negative = regenerative braking).

**Two real data issues found, same failure modes already catalogued for the
BMS extract (§10):**
- `gps_time` corrupt again — one 2026-08-20 partition spanned April 16
  through August 20. `event_datetime` is used as the day key, same fix as
  `phm_features.py`.
- `instantaneous_power` **does not exist before 2026-08-04** — confirmed by
  bisecting directly against the source (absent 08-03, present 08-04), not
  inferred. Comparing a missing column directly against a threshold would
  have evaluated `NaN > x` as `False` rather than `NaN`, silently reporting
  ~175 of the 195 days as "not under load" instead of "unmeasured." Routed
  through `.where()` / `sum(min_count=1)` instead, so power/load/regen
  features are correctly `NaN`, not `0`, for those days.

**Output:** `data/processed/mcu_daily_features.parquet` — 37,245
vehicle-days, 250 vehicles, 2026-02-09 → 08-23 (gitignored, like every other
`data/processed/` table).

**Why this matters:** DTC code `90.91` ("Overheat machine", MCU/Motor) is 63%
of every DTC ever raised — the single largest fault category in the fleet —
and `dtc_forecast.py` (§9A) already found it unforecastable as a binary
target precisely *because* it's near-universal (98%+ of the fleet eventually
raises it, so "will it occur" has no discriminative power). That's a
statement about the label's shape, not proof the motor's condition is
unknowable. Raw motor telemetry lets the severity/timing question be asked
directly instead — see §9C.

**Caveat on exposure thresholds:** `MOTOR_OVERHEAT_C` (120°C) and
`MCU_OVERHEAT_C` (80°C) are round numbers chosen to sit clearly inside the
observed range, **not calibrated limits** — unlike the battery pack's 41°C
threshold, which came from real ticket text ("SEVERE, above threshold"). No
equivalent ticket-derived limit exists yet for the motor. Treat
`min_motor_hot` / `min_mcu_hot` as exploratory until cross-checked against
90.91's actual `first_occurrence` temperatures.

---

## 5. The pipeline

```
S3 raw telemetry ──► s3_ingest.py ──► data/raw/s3_inventory.csv
                          │
                          ▼
                   s3_features.py ──► data/processed/daily_features_s3.parquet
                          │                        (31,539 × 44)
esc energy ──► esc_ingest.py ──► data/processed/esc_daily.parquet
                          │
ambient (Open-Meteo) ──► fetched inline by vehicle_risk.load_daily()
                          │                        ──► data/processed/ambient_nagpur.csv
DTC events-summary ──► dtc_summary.py ──► data/processed/dtc_summary.csv
                          │
maintenance tickets ──► phm_labels.py ──► target event sets (censoring-safe)
                          │
                          ▼
          alarm_index.py (shipped) / dtc_validate.py / dtc_propensity.py
                          │
                          ▼
                     outputs/*.csv
```

### 5.1 `s3_features.py` — 236M rows → one row per vehicle-day

Streams each day partition from S3, aggregates, discards the raw. ~1000:1
reduction — 7.67 GB in, a few MB of daily cache out.

Design decisions, each driven by a measured defect:
- Day key is `event_datetime`, **not** `gps_time` — the latter carries epoch-0,
  year-2038, year-1032 and year-9032 corruption.
- Deduplicates on `(vehicle, gps_time)` — ~8% of rows are duplicates.
- Exact zeros in voltage/SOC/SOH/temperature/cell-volt are scrubbed to NaN as
  sentinels. **Current is not scrubbed** — its 11% exact-zero rate is genuine
  (vehicle at rest).
- Aggregates use **percentiles, never `max`** — a single dropout row makes
  `max` meaningless.
- Insulation `1200` is a **sentinel meaning "contactors open, not measuring"**,
  not a reading — masked before use (§10.3).
- Every exposure feature is emitted as both a total and a **rate per logged
  hour** — raw uptime is *inversely* related to risk (`hours_logged` scores
  AUC 0.43 standalone) because vehicles logging fewer hours are already
  off-road.

**Thermal dose is Arrhenius-weighted:**

```
damage_rate(T) = 2 ^ ((T − 30) / 10)
```

Degradation roughly doubles per +10 °C. Not a fitted curve — reaction kinetics
— which is why it generalises. Beat plain minute-counting (AUC 0.786 vs 0.736)
in the original day-level ticket evaluation.

### 5.2 `phm_labels.py` — ticket label construction, censoring-safe

`is_machine_generated()` detects machine tickets **by their text** (59 of 494
"human" rows carry `Auto-generated:` issue text, all in July), not by which
export they came from. `event_sets()`'s `primary` target uses this — not
`cause.notna()`, which was tried first and was wrong twice: it censored recent
tickets (RCA completion decays 100% in April → 65% in July → 17% in August)
while simultaneously admitting 21 machine-written rows that happened to have a
cause filled.

### 5.3 `dtc_summary.py` / `dtc_validate.py` / `dtc_propensity.py` — the new work

Covered in detail in §4.4, §7, §8, §9.

### 5.4 `alarm_index.py` — the shipped deliverable

No machine learning. A weighted, percentile-normalised tally. Full mechanism
and weight justification in §6.

---

## 6. How the shipped model works

`alarm_index.py` — the **Chronic Thermal Stress Index**.

### 6.1 Why no ML

Six times, a trivial baseline beat a trained model:

| Comparison | Baseline | Learned model |
|---|---|---|
| Vehicle propensity vs. tickets, 4 windows | Physics **0.221–0.258** | LightGBM 0.082–0.223 |
| Forward alarm burden (our own rules) | Persistence **0.606** | LightGBM 0.526 |
| Day-level tickets + cooling features | Phase 1 only **0.173** | +85 features 0.166 |
| Day-level tickets | Physics 0.690 AUC | LightGBM 0.688 AUC |
| Day-level tickets + energy | — | +5%, inside noise |
| Conditional thermal residual | Raw dose 0.317 | Residual 0.328 (marginal, R²=0.731 but fleet too homogeneous) |

With ~250 vehicles and a few hundred label events, a model with hundreds of
parameters is variance-limited — more freedom than the data can constrain, so
it fits noise. A physics prior has none to overfit with. (§9 breaks this
pattern for the first time — see there.)

### 6.2 The five steps

1. **Measure raw exposure per vehicle-day** against the documented thresholds
   (41 °C, 0.05 V cell spread, 10-point SOC spread, zero heat rejection under
   load).
2. **Weight temperature by Arrhenius damage**, not just duration — a pack at
   38 °C all day accumulates real dose without ever crossing 41 °C, and this
   is tracked separately from minutes-over-threshold in the output.
3. **Normalise by logged hours** — minutes per logged hour, not raw minutes.
4. **Convert each component to a fleet percentile (0–100)** — components
   measure incompatible units (minutes, °C, volts) and this also makes the
   index robust to seasonal drift, since a hot week raises every vehicle's
   absolute exposure but not its *ranking*.
5. **Combine with weights:**

```
stress_index = (3.0×thermal + 2.0×cooling + 1.0×soc_imbalance + 0.5×cell_diff) / 6.5
```

### 6.3 Where the weights come from — v1 (ticket-based) and v2 (DTC-recalibrated)

The original (v1) weighting was set from ticket-based evidence, before any
ground truth independent of our own telemetry existed:

| Component | v1 weight | Original evidence |
|---|---|---|
| Thermal | 3.0 | Only feature surviving every day-level validation. Single-feature AUC 0.786. |
| Cooling | 2.0 | `tgrad` ranked #1 feature in Phase 1; 53% of DTC episodes in the *old, tiny* 2.6-hour DTC snapshot were HVAC/Coolant Pump. |
| SOC imbalance | 1.0 | Weak but positive against tickets: AUC 0.533. |
| Cell diff | 0.5, demoted | Measured AUC 0.450 against tickets — *below chance*. |

Once `dtc_summary.py` produced real ECU-raised faults, `recalibrate_weights.py`
refit the weights properly: a non-negative least-squares fit of severity-weighted
real fault burden on the four fleet-percentile components (n=245, stable across
5-fold CV — see the per-fold table the script prints). **This told a materially
different story than v1 assumed:**

| Component | v1 weight | **v2 weight** | NNLS coefficient (mean ± std, 5 folds) |
|---|---|---|---|
| Thermal | 3.0 | **1.2** | 1.23 ± 0.17 |
| Cooling | 2.0 | **0.0** | 0.04 ± 0.10 |
| SOC imbalance | 1.0 | **5.0** | 4.93 ± 0.23 |
| Cell diff | 0.5 | **0.3** | 0.29 ± 0.22 |

`R² = 0.259` for this fit against real weighted fault burden — real signal, and
substantially higher than any single component's univariate correlation
squared (thermal alone: 0.31² ≈ 0.10), confirming the combination adds real
information. Modest in absolute terms, because these four telemetry components
see none of the motor (MCU) or HVAC fault families that `dtc_propensity.py`
(§9) captures separately.

**SOC imbalance — rated "weak" under v1 (AUC 0.533 against noisy, human-filed
tickets) — is by a wide margin the strongest real-fault predictor.** Thermal is
real but a distant second. Cooling's fitted weight collapsed to ~0, but **this
does not mean the cooling circuit is unimportant** — it means cooling's
correlation with real faults (ρ=0.10, not independently significant) is
already captured by thermal + SOC imbalance jointly, i.e. it is *redundant for
ranking*, not *irrelevant for diagnosis*. `why()` still reports cooling
gradient and heat rejection whenever they're elevated, regardless of the score
weight — a mechanic still needs to know *where* to look even when the number
didn't need that information to rank the vehicle as risky.

**A caveat found while applying this:** 93.5% of vehicles read *exactly zero*
minutes of SOC imbalance over a trailing 30-day window. Percentile ranking on
a distribution this zero-inflated is closer to binary ("did this happen at
all") than graded ("how severe") — any nonzero reading jumps from the ~47th
percentile (where all the zero-vehicles tie) straight into the 90s+. Now that
SOC imbalance carries the dominant weight, this means the exact ordering among
non-thermally-driven vehicles in the top ranks is coarser than it looks. The
NNLS fit itself isn't fooled (it sees the underlying values, not the
percentile), but the *deployed* score inherits the quirk. Worth fixing next:
rank only among nonzero vehicles, or blend percentile with a minimum
effect-size gate.

### 6.4 Worked example — MH40DC0462, rank 1 (v2 weights)

| Component | Percentile | Weight | Contribution |
|---|---|---|---|
| Thermal | 100.0 | 1.2 | 120.0 |
| Cooling | 90.9 | 0.0 | 0.0 |
| SOC imbalance | 98.8 | 5.0 | 494.0 |
| Cell diff | 91.1 | 0.3 | 27.3 |
| | | 6.5 | **641.3 / 6.5 = 98.7** |

Unchanged as rank 1 under either weighting — it is extreme on every component,
so the reweighting doesn't move it. It also has 17 real DTC faults recorded, 6
of them Critical, 7 in BMS — see §7. The reweighting's effect is visible
further down the list: vehicles driven mainly by a nonzero SOC-imbalance
reading (e.g. MH40DC0122, MH40DC0145) now enter the top 10 where they
previously wouldn't have, which is the §6.3 caveat in practice.

### 6.5 What the index does and does not tell you

**Does:** which vehicles are accumulating degradation stress fastest. Lifetime
thermal dose quartiles show a 3.7x spread in ticket-rate (0.63 → 2.32 events
per 100 days) — that is the pack-life-protection case (§12.2).

**Does not:** when a vehicle will fail. No run-to-failure data exists.

**As of this session, it is no longer unvalidated:** §7 shows it correlates
significantly with independent, real ECU fault data.

---

## 7. Validating the stress index against real faults

`dtc_validate.py`. First non-circular check in the project — DTCs are raised
by the vehicle's own ECU, not derived from our telemetry or dependent on a
human filing a ticket.

**Numbers below are post-recalibration (v2 weights, §6.3).** Re-running this
check after the reweighting showed the recalibration was a genuine
improvement, not just a reshuffling — every correlation against real faults
strengthened:

| DTC target | Spearman vs. `stress_index` (v1 → v2) | p (v2) | AUC (v2, above-median split) |
|---|---|---|---|
| n_faults | 0.311 → **0.388** | 3.0e-10 | 0.692 |
| **weighted_faults** (severity-weighted) | 0.321 → **0.384** | **5.1e-10** | **0.703** |
| n_critical (Critical-severity only) | 0.232 → **0.286** | 5.2e-6 | 0.656 |
| n_bms faults | 0.237 → **0.314** | 5.0e-7 | 0.663 |
| n_hvac faults | 0.114 → 0.129 | 0.043 | 0.552 |

Band gradient (does "critical" band actually fault more in reality?) — also
sharper post-recalibration:

| Band | Vehicles | Mean real faults | Mean weighted faults | Mean Critical DTCs |
|---|---|---|---|---|
| critical | 25 | **13.36** | **30.12** | **3.0** |
| serious | 37 | 10.84 | 19.27 | 1.0 |
| watch | 61 | 10.66 | 18.69 | 0.9 |
| ok | 122 | 9.50 | 16.03 | 0.7 |

The "critical" band's mean Critical-DTC count (3.0) is now over **4x** the "ok"
band's (0.7) — versus 2.1x before recalibration. Still a moderate correlation
in absolute terms (ρ≈0.38 explains ~15% of variance) — real signal, meaningfully
strengthened by the reweighting, not proof, and not something to oversell
operationally.

Top of the stress index does show elevated real DTC activity: of the top 15 by
`stress_index`, most carry double-digit real fault counts against a fleet mean
under 10, and several (MH40DC0462, MH40DC2643, MH40DC0528, MH40DC0146) carry
5–8 Critical-severity DTCs each.

**Caveat on timing:** `07_alarm_index.csv` is scored on a 30-day trailing window
ending 2026-08-05; DTC data spans 2026-05-30 → 08-11. The windows overlap
substantially rather than being strictly sequential, so this is a
**concurrent-validity check** ("does the index agree with roughly-simultaneous
real fault activity"), not a forward-prediction test. §9 is the forward test.

---

## 8. Legacy DTC tooling — `dtc_extract.py`

Kept for the raw `/api/events` endpoint, which is occasionally necessary when
episode-level duration (not just occurrence) matters and the summary
endpoint's chunk-width caveat (§4.4) is unacceptable. Implements day-chunking
with a real time budget (not just a page-count cap, since the true bottleneck
is ~10–12s/page server-side regardless of payload), per-day checkpointing so a
long run can resume, and `verify()`, which reports coverage honestly and exits
non-zero on a short pull — the earlier version of this script (now deleted)
silently reported success after fetching 0.1% of a requested five-month range.

Not used as the primary DTC path any more; `dtc_summary.py` supersedes it for
anything that doesn't need exact episode boundaries.

---

## 9. Forward prediction of real fault burden — the first ML win

`dtc_propensity.py`. Everything else in this project predicted either
sparse/biased maintenance tickets or our own threshold rules on our own
telemetry. This predicts **real DTC fault burden** — raised by the vehicle's
ECU — from telemetry that ends *before any DTC data exists at all*.

**Why this split has no leakage path, by construction:** DTC data only exists
from 2026-05-30 onward. Features are built from 2026-02-05 → 05-29 —
telemetry that predates the DTC observation window entirely. Target is real
fault burden across the full June–August DTC window. Features and target do
not overlap in time even by one day.

| Model | Spearman | p | AUC (above-median) | Lift@20 |
|---|---|---|---|---|
| A. Physics (Arrhenius dose, unfitted) | 0.100 | 0.13 (not significant) | 0.547 | 1.10 |
| B. Ambient-adjusted temp excess | 0.112 | 0.091 (borderline) | 0.526 | 1.14 |
| **C. LightGBM (out-of-fold, 5-fold)** | **0.280** | **1.8e-5** | **0.619** | **1.61** |

**For the first time in this project, a learned model clearly beats the
physics baseline** — 0.28 vs. 0.10, and the physics baseline isn't even
statistically significant here on its own. n=228 vehicles.

**Why here and nowhere else, most likely:** every earlier target (tickets, our
own single-mechanism alarm rules) was dominated by one failure mode —
temperature. Real DTC burden aggregates genuinely different fault families in
one number: motor overheat (MCU), HVAC (pump/compressor/bus voltage), and BMS
(cell balance, contactor, precharge, pack thermal). A single thermal-dose
feature cannot capture a multi-causal target; a model combining feature groups
can. The top-12 importances support this reading directly — a real mix, not
thermal dominance:

```
soc_spread_p95_mean          pack_over_coolant_p95_mean    cell_delta_p95_slope30
tpack_spread_p95_mean        coolant_in_excess_p95          soh_min_slope30
coolant_dt_underload_mean    arr_dose_rate_slope30          tgrad_p95_slope30
min_nocool_rate_mean         insulation_min_p05_p95         min_nocool_rate_p95
```

Imbalance, cooling, thermal *trend* (not just level), and SOH trend all
contribute — consistent with a genuinely multi-causal target.

**How to read this result honestly:** ρ=0.28 means the model explains roughly
8% of the variance in future fault burden. That is real and statistically
solid (p=2e-5), and it is the first time this project has produced a
model-beats-baseline result on anything — but it is a moderate signal, not a
breakthrough, and lift@20=1.61 (vehicles flagged in the top 20 carry 1.61x the
fleet-average future real-fault burden) is the honest operational takeaway.

**What has not yet been done, and should be (§11):** bootstrap confidence
intervals across multiple feature/target window choices, the same rigour
applied to `vehicle_risk.py`'s physics-vs-learned comparison. One window's
result, however clean the leakage story, is one data point.

---

## 9A. Forecasting SPECIFIC upcoming fault types

`dtc_forecast.py`. §9 asked whether telemetry predicts *aggregate* future fault
burden. This breaks that down by fault family — the operational question is
never "will something go wrong", it's "what, and should I act now" — using the
same leak-free design: features from 2026-02-05 → 05-29, strictly before any
DTC data exists; target is whether each fault family occurs at all in the full
DTC window, 2026-05-30 → 08-11.

| Fault family | Base rate | Best baseline (unfitted) | LightGBM | Verdict |
|---|---|---|---|---|
| **Charging Current Alarm** (dominant Critical DTC — 175 records, 71 vehicles) | 30.7% | **SOC imbalance: AUC 0.740** | 0.660 | **Forecastable, months ahead** |
| Any Critical-severity fault | 39.0% | SOC imbalance: 0.686 | 0.642 | Forecastable |
| Any BMS fault | 43.3% | SOC imbalance: 0.649 | 0.652 | Forecastable |
| Cell balance alarm | 10.4% | LightGBM: 0.654 | — | Forecastable, but n=24 positives — treat cautiously |
| Any VCU/CAN-bus fault | 28.6% | ~0.51 (chance) | 0.443 | **Not forecastable** — likely genuine mechanical/wiring failure, not a slow-building telemetry-visible condition |

*(Numbers above are from the current `daily_features_s3.parquet` build, which
also added the pack-asymmetry columns in §9D — 2 of 182 day-partitions failed
to rebuild under memory pressure this run (`2026-05-27`, inside the feature
window, and `2026-06-15`, outside it), which shifts every baseline AUC by
~0.005–0.01 from the previously-reported figures through nothing more than
one fewer day of telemetry per affected vehicle. Re-running `s3_features.py`
on a less memory-constrained machine should recover both days.)*

**SOC imbalance from Feb–May forecasts a Charging Current Alarm in Jun–Aug with
AUC ~0.74 — a single unfitted feature, months of lead time, zero overlap
between feature and target windows.** This is the strongest number in the
entire project, and it confirms the §6.3 recalibration finding from a
completely independent angle: SOC imbalance isn't just correlated with
concurrent real faults, it *forecasts* the single largest fault family in the
fleet, well ahead of when it fires.

The same pattern as everywhere else in this project holds here too — simple
baselines beat LightGBM on every target with enough data to trust (0.74 vs
0.66 on the best one). The lone exception, cell balance alarm, has only 24
positive vehicles; a result that thin is directional, not settled.

**Why VCU/CAN faults don't forecast, most likely:** wiring damage, connector
corrosion, and chafing are physical/mechanical events, not a slow degradation
process that shows up in electrical or thermal telemetry beforehand. This is a
useful negative result — it tells you not to expect a telemetry-based warning
system to catch this failure mode; physical inspection has to.

Per-vehicle scores for every forecastable target are in
`outputs/11_dtc_forecast_by_fault_type.csv`, and folded into
`outputs/15_Fleet_Risk_Report.xlsx`'s **Upcoming Fault Risk** sheet — the one
forward-looking view in that workbook; every other sheet there describes
current or past state.

---

## 9B. Every telemetry parameter vs. every upcoming target — `correlation_matrix.py`

§9A's feature importance only ever looked at the single best-forecasting
target. This asks the fuller question directly: of the ~44 curated telemetry
parameters, which ones actually correlate with which specific upcoming
fault/window, across every target this project has established (the 5 DTC
fault families from §9A, plus the survival event and days-to-breakdown from
§10B)?

**Method:** Spearman rank correlation, one (feature, target) grid, 308 tests
total (44 features × 7 targets). Each target is its own family for
Benjamini-Hochberg FDR correction (`p_fdr < 0.05`) — correcting across the
pooled grid would let strong targets' false positives eat weak targets'
significance budget, and vice versa.

**Result — two features, doing essentially all the work that survives correction:**

| Target | Significant features (p_fdr < 0.05) | n |
|---|---|---|
| Charging Current Alarm | `soc_spread_p95_mean` (ρ=+0.395), `soc_spread_p95_p95` (ρ=+0.349) | 229 |
| Any Critical-severity fault | `soc_spread_p95_mean` (ρ=+0.322), `soc_spread_p95_p95` (ρ=+0.309) | 229 |
| Any BMS fault | `soc_spread_p95_p95` (ρ=+0.273), `soc_spread_p95_mean` (ρ=+0.261) | 229 |
| Cell balance alarm | `soh_min_slope30` (ρ=+0.269) — worsening SOH trend | 228 |
| Any VCU/CAN-bus fault | *(none)* | 229 |
| Survival event (telemetry-relevant breakdown) | *(none)* | 91 |
| Days-to-breakdown among the 23 events | *(none)* | 23 |

**What this confirms, from a third independent angle:** SOC imbalance
(`soc_spread_p95`) isn't just this project's best unfitted baseline (§9A) and
the dominant recalibrated weight (§6.3) — it's the *only* feature that
survives honest multiple-testing correction against three separate fault
targets. Three different methods (weight recalibration, forward AUC,
FDR-corrected correlation) converge on the same one signal. `soh_min_slope30`
(declining state-of-health trend, not level) is a second, independent,
smaller signal specific to cell-balance faults.

**What this also confirms as a real negative, not a gap:** nothing survives
correction for VCU/CAN faults (matches §9A exactly — physical/mechanical, not
telemetry-visible) or for either survival target. The survival grid's top raw
correlations (e.g. `arr_dose_rate_slope30` at ρ=+0.527 with days-to-breakdown)
look strong but are computed on n=23 or n=91 and evaporate the moment FDR
correction is applied — the same small-sample wall §10B already identified,
now shown quantitatively rather than asserted.

Full grid (308 rows: feature, target, rho, p, p_fdr, n, significant) in
`outputs/16_correlation_matrix.csv` (plus the styled `17_Correlation_Matrix_Report.xlsx`).

---

## 9C. What telemetry looks like right before a fault fires — `dtc_precursor.py`

**This is not a forecasting result.** Every `*_forecast.py` / `*_survival.py`
/ `*_propensity.py` module above enforces `FEATURE_END < TARGET_START` so a
score can be produced for a vehicle whose outcome is genuinely still unknown
— that discipline is what makes those numbers deployable. This module asks a
different, retrospective question instead: for faults that **have already
happened**, what did BMS and MCU telemetry look like immediately beforehand?
There is no leak-free boundary to enforce, because the event is already known
when its own lead-in window is read. The output is a description of
precursor *signatures*, not a risk score — it is deliberately **not** wired
into `alarm_index.py`, the propensity models, or the Fleet Risk Report, and
its p-values should never be read as validating a forecast.

**Why now:** no earlier module had motor telemetry to test, so the question
of whether a *battery*-side signal (thermal load, SOC imbalance) shows up
before a *motor* fault, or vice versa, had never been asked.

**Method — case-crossover, the vehicle as its own control.** Comparing
"vehicles with high thermal dose" to "vehicles with low thermal dose" would
mostly rediscover that some buses just run hot always (the same confound
`thermal_residual.py` was built to remove). Instead: for each DTC episode
(consecutive active days collapsed, 1-day gap tolerance), the 3 days
immediately before it are compared against **that same vehicle's own**
quiet-period baseline — every day *not* within 10 days of any episode of that
fault family for that vehicle. Wilcoxon signed-rank per feature,
Benjamini-Hochberg FDR-corrected within each fault family (reusing
`correlation_matrix.py`'s `fdr_bh`). Requires day-level DTC occurrence dates
(`dtc_summary_daily.csv`, produced by `dtc_summary.py --chunk-days 1` — the
usual 20-day-chunked `dtc_summary.csv` smears episodes across up to 20 days
and can't be used here), a `MIN_EPISODES=15` gate per (target, feature), same
as every other small-sample gate in this project.

**Finding:** ambient/duty-cycle-adjusted thermal excess (`tmax_excess`,
`coolant_in_excess`) rises, and SOH measurably declines, in the 3 days before
a fault — replicated across every fault family tested (p as low as ~1e-222,
up to 1,551 paired episodes). This **corroborates `thermal_residual.py`'s
finding (§6.1) via a completely independent method** — a retrospective,
within-vehicle confirmation of the same thermal signal that the day-level
ticket evaluation found, this time against real DTC episodes instead of
maintenance tickets.

**A caveat found by checking episode overlap directly, not assumed:**
`any_mcu_fault` and `any_hvac_fault` episodes coincide within 3 days 64% of
the time (996/1,551) — their result tables are **not independent
confirmation** of the same signature, most likely the same underlying events
under two different DTC labels. `any_mcu_fault` vs. `any_bms_fault` overlap
only ~15%, which is closer to genuinely separate evidence.

**How this feeds back into deployable work:** any feature found significant
here is a *candidate* for a future engineered forecasting feature (e.g. "the
trailing 3-day slope of X"), to be re-tested the correct way — chronological,
forward split, beat-the-baseline — in a propensity/forecast module. Nothing
here ships as-is.

Full grid in `outputs/24_dtc_precursor_signature.csv` (target, source,
feature, n_episodes, n_vehicles, median_delta, direction, p, p_fdr,
significant).

---

## 9D. MCU features, within-vehicle pack asymmetry, and score calibration

Three additions to `dtc_forecast.py`, all reusing data already on disk — no
new ingestion. Prompted by an external review of the project; each is
measured, not assumed to help.

**1. MCU/motor telemetry as candidate features.** Every earlier version of
`dtc_forecast.py` only ever saw battery-pack features. `mcu_features.py`'s
motor/controller temperature and thermal-dose features (22 columns:
`motor_temp_p50/p95/p99`, `mcu_temp_p50/p95/p99`, `motor_speed_p95`,
`motor_arr_dose_rate`, `mcu_arr_dose_rate`, `min_motor_hot_rate`,
`min_mcu_hot_rate`, each as a window mean and p95) are joined in as
candidates, 99% coverage across 247 vehicles over the same leak-free feature
window. **Deliberately excluded: power draw, load minutes, regen minutes.**
The power sensor doesn't exist before 2026-08-04 (§4.5), and this feature
window ends 2026-05-29 — checked directly (`power_abs_p95` etc. are 100% NaN
over the whole window), not assumed from the schema-change date alone. The
reviewer's specific suggestion ("motor load/regen intensity plausibly drives
charging-current stress") is untestable with this feature window; it becomes
testable once six more months of power data accumulate.

**2. Within-vehicle pack asymmetry (`vehicle_risk.pack_asymmetry_features`).**
`soc_spread_p95` (§9A/§9B's dominant signal) is magnitude-only —
`max(pack) - min(pack)` can't distinguish "pack C is always the low one" from
"a different pack drifts low each day." `s3_features.py` now also computes
each pack's signed daily deviation from that vehicle's own 3-pack mean SOC
(`soc_dev_{a,b,c}_mean`) — self-referencing, since three packs on one bus
share ambient and duty cycle, so it needs no fleet-percentile normalisation
at all (unlike `soc_spread_p95`). Fleet-wide this already shows a real,
non-random pattern: pack A averages **+0.38** points above its vehicle's own
mean, pack B **+0.10**, pack C **−0.49** — packs aren't interchangeable.
Two vehicle-level features come out of it: `pack_asym_magnitude` (signed mean
deviation of whichever pack sits furthest out over the window) and
`pack_asym_consistency` (fraction of days that same pack is also that day's
outlier — near 1.0 for a persistent imbalance, near 0.33 for noise).

*Requires rebuilding `daily_features_s3.parquet`* (`python s3_features.py
--workers 8`) — the columns don't exist in a feature table built before this
change; `dtc_forecast.py` degrades gracefully (prints a warning, proceeds
without the feature) if they're missing.

**Result:** as a standalone unfitted baseline, `pack_asym_magnitude` doesn't
beat `soc_spread_p95` on any target (AUC 0.48–0.63 vs. 0.51–0.74) — expected,
since a persistently-divergent pack drives both metrics, so they're
correlated, not independent. But it adds real information *inside* the model:
for Charging Current Alarm (the best-forecasting target), `pack_asym_magnitude`
is the **#2 most important LightGBM feature**, immediately behind
`soc_spread_p95_mean` and ahead of every cooling/insulation feature. LightGBM
AUC on that target moved from 0.624 (BMS-only features) to 0.660 (BMS + MCU +
pack asymmetry) — a real gain, though still short of the unfitted SOC-imbalance
baseline (0.740), so the §9A verdict (*forecastable, but ML doesn't beat the
simple baseline*) is unchanged. This is a genuine second signal, not a
replacement for the first.

**3. Out-of-fold isotonic calibration (`dtc_forecast.calibrate_oof`).** AUC
says the ranking is good, not what a score *means*. Every raw LightGBM score
is now also calibrated via isotonic regression, refit per CV fold — same
leak-free discipline as the classifier OOF loop itself, so a vehicle's
calibrated score never saw its own label at either stage. Both scores are
written to `outputs/11_dtc_forecast_by_fault_type.csv`
(`risk_<target>` and `calibrated_risk_<target>`).

| Target | Brier (raw) | Brier (calibrated) | Verdict |
|---|---|---|---|
| Any Critical-severity fault | 0.2276 | 0.2317 | calibration made it worse — keep raw score |
| Any BMS fault | 0.2342 | 0.2401 | calibration made it worse — keep raw score |
| Any VCU/CAN-bus fault | 0.2376 | 0.2121 | calibration helps |
| Charging Current Alarm | 0.1948 | 0.1976 | calibration made it worse — keep raw score |
| Cell balance alarm | 0.0947 | 0.0938 | already close to calibrated |

**Honest result, not the one hoped for: calibration mostly doesn't help at
this sample size, and helps most (VCU) on the one target that isn't
forecastable to begin with.** With ~230 vehicles and 5-fold CV, the isotonic
fit itself has very little data per fold to work with, and can overfit the
raw score's own idiosyncrasies rather than genuinely correcting its
calibration. Both columns are shipped so a depot manager *can* read a
probability where the calibration genuinely helped, but the raw ranking score
remains the one this project actually recommends acting on — same "don't
report a win that isn't there" discipline as everywhere else here.

---

## 10. Data defects catalogue

Every one of these was measured; each drives a decision in the code.

| # | Defect | Magnitude | Handling |
|---|---|---|---|
| 1 | Corrupt `gps_time` | epoch-0, 2038, 1032, 9032 values | Day key is `event_datetime` |
| 2 | Duplicate timestamps | ~8% of rows | Dedupe on `(veh, gps_time)` |
| 3 | Sentinel zeros | ~0.05% in V/SOC/SOH/T | Scrubbed to NaN |
| 4 | Genuine zeros in current | 11% | **Not** scrubbed — vehicle at rest |
| 5 | `insulation = 1200` | ~35% of samples | Contactor-gated sentinel, masked |
| 6 | Coolant floor `-10` | sensor sentinel | Masked |
| 7 | Dirty ticket categoricals | 47 `alarm_type` variants for ~8 concepts | Normalised in `phm_labels.py` |
| 8 | Dead ticket columns | `resolved_at`, `asset_tag`, `fault_code`, `battery_pack_id_serial_number` 100% null | Ignored |

### 10.1 Measurement resolution — the hard ceiling

| Channel | Resolution | Needed for ICA/DVA/ECM | Gap |
|---|---|---|---|
| Pack voltage | **1 V** → 4.81 mV/cell | ~1 mV/cell | **5x too coarse** |
| SOC | 1% | 0.1% | 10x |
| Temperature | 1 °C | 0.1 °C | 10x |
| SOH | 5 distinct values fleet-wide | 0.1% | unusable |

This is a configuration/telematics-downsampling issue, not a hardware limit —
production BMS front-ends resolve to 0.1 mV. Rules out electrochemical
modelling (PyBaMM, ICA/DVA) and absolute internal-resistance estimation until
fixed. Per-sample `R0 = ΔV/ΔI` returns *exactly* 129.03 mΩ at every excitation
threshold tested — that is the quantisation lattice, not the battery.

### 10.2 The maintenance-ticket label problems (historical, kept for reference)

RCA completion decays sharply with recency:

| Month | Tickets | `cause` filled |
|---|---|---|
| April | 44 | 100.0% |
| May | 182 | 98.9% |
| June | 128 | 85.9% |
| July | 134 | **64.9%** |
| August | 6 | 16.7% |

Reporting lag is 0–1 days, so this is a genuine process change, not backlog —
human reporting wound down and machine-generated tickets took over in July.
Split sensitivity on this label showed precision@10 swinging 4x (0.100 →
0.400) purely on where a test cut fell relative to the collapse. This is the
central reason DTC data (§4.4, §7, §9) matters — it is not subject to this
failure mode at all.

### 10.3 Insulation is contactor-gated — decoded this project

`1200` looked bimodal until cross-tabbed against contactor status:

| Contactors | Insulation p25 / p50 / p75 |
|---|---|
| Open (0) | 1200 / 1200 / 1200 |
| Closed (1) | 86 / 88 / 122 |

`1200` is a **sentinel meaning "pack isolated, not measuring"**, not a
reading. An initial `<100` threshold flagged 62.7% of samples — it was
detecting "contactors closed," not a fault. Real faults sit below ~85
(0.13% of samples under 80). Masked accordingly in `s3_features.py`.

### 10.4 Efficiency drift is seasonal, not degradation

`phase2_energy.py`'s efficiency-drift metric showed 95% of the fleet getting
*more* efficient over the observation window (median −0.108 kWh/km per 30
days). Batteries don't improve. Nagpur runs ~45 °C in May and monsoon by
August — AC/cooling load collapses and kWh/km falls with it. Unusable as a
degradation proxy without ambient normalisation, which is why ambient
temperature (`ambient_nagpur.csv`, joined via Open-Meteo, free) was added.

---

## 10A. Real breakdown data — the first genuine event data in this project

Depot breakdown/reconciliation logs (`data/raw/breakdown_logs/`, 12 monthly
Excel files, Khapri + Wathoda + Lakadganj, March–July 2026) were added to the
project. Unlike every prior label source, these carry **three real
timestamps per incident** (reporting → mechanic-attend → resolved), root
cause text, action taken, spare part used, and a KM-loss figure — genuine
downtime duration and a real economic figure, neither of which existed here
before.

`breakdown_ingest.py` consolidates all 12 files: **251 incidents, 144
vehicles**, 140 overlapping the telemetry fleet. Data-quality issues found
and fixed, not silently patched over:

- April-Wathoda and April-Lakadganj shared 18 identical rows (vehicle, date,
  complaint) — a copy-paste template artifact. Resolved: Wathoda (the larger,
  more complete file) kept; the matching Lakadganj rows dropped.
- One row carried year 2025 in a file titled 2026 — corrected.
- `fault_group` was free text with ~40 spellings for ~10 real categories
  (same problem as `alarm_type` in the ticket log) — normalised via
  `normalise_fault_group()`.
- Khapri's July file lost 12 of 14 rows to the same month/day fill-bug seen
  in the ticket log's earlier data — dropped, not guessed at.

Median computed downtime: **1.0 hour** (n=124 with both timestamps) —
consistent with the maintenance-ticket log's figure from a completely
different source, a good sanity check that this data is real.

### The naive cross-check, and why it needed a random baseline

First pass: 48.5% of post-May-30 breakdowns had *some* DTC on the same
vehicle within a ±3/+1 day window. That looked like confirmation. **A
random-date-shuffle baseline hit 51.8%** — statistically identical. The
near-ubiquitous DTCs (Motor Overheat on 98% of the fleet) make almost any
window match something, breakdown or not. Restricted to **Critical-severity
DTCs only**: 8.3% real vs. 6.1% random, 1.38x lift, n=11 — directionally
positive, too small to call proven. Restricted further to the clean
`HV/Battery` category (the tightest, most defensible pairing): only **5**
breakdowns fall inside the DTC observation window at all — too few for any
conclusion (empirical p=0.375 against a random-baseline test). **Sample size,
not absence of a real effect, is the binding constraint on this check.**

## 10B. Genuine survival / RUL modelling — `survival_model.py`

The capability every propensity model in this project approximated but never
achieved: real time-to-event estimation using `scikit-survival`
(Kaplan-Meier, Cox PH, Random Survival Forest), with the breakdown log's own
first-incident timestamp as the event and telemetry from the 30 days *before*
the observation window as covariates — no leakage path, same discipline as
every other forward model here.

**Run three times, varying which breakdowns count as "the event," because
the choice matters enormously:**

| Event definition | Events / vehicles | Best concordance | Verdict |
|---|---|---|---|
| **Any breakdown** (incl. tyre, accident, steering) | 52 / 92 | 0.534 (Cox PH) | **Negative.** Telemetry cannot and should not predict a tyre puncture; mixing it in destroys the signal. |
| **Telemetry-relevant** (HV/Battery + AC/Cooling + Electrical/ITMS) | 23 / 92 | **0.646 (Random Survival Forest)** | **First positive survival result in the project** — meaningfully above chance, though CV std (±0.134) is wide at this sample size. |
| **HV/Battery only** | 9 / 92 | 0.600 (physics, no CV) | Too few events (9) for cross-validated comparison — reported honestly as inconclusive, not forced. |

Concordance index is survival analysis's AUC-equivalent: 0.5 = chance,
1.0 = perfect ranking.

**The finding that matters most operationally:** restricting the event
definition to what telemetry can plausibly see turns a negative result
(0.534, indistinguishable from chance) into a real one (0.646). This is the
same lesson as `dtc_forecast.py`'s per-fault-type breakdown finding CAN-bus
faults unforecastable while charging alarms were — *which* target you ask a
model to hit matters as much as the model itself.

**A bug caught before it shipped:** the first pass reported "fleet median
time-to-first-breakdown: ~4 days" against a Kaplan-Meier curve still at 88%
survival probability at 30 days — a direct contradiction. Cause:
`np.searchsorted` requires an ascending array; survival probability is
monotonically *decreasing*, so the search returned a meaningless index.
Fixed to search directly for the first point where survival drops to ≤50%.
Corrected figure: fleet median unreached within the 152-day window for both
the telemetry-relevant and HV/Battery-only event definitions (>50% of the
fleet is still breakdown-free at the end of the observation period, which is
the actually-good news this fleet's reliability data supports).

**Why only 92 of 144 breakdown-log vehicles were usable:** the survival
clock starts at the breakdown log's own origin (2026-03-01) so every
vehicle's "time at risk" is measured consistently, but that requires 30 days
of telemetry *before* March 1 — vehicles onboarded later (a 44-vehicle cohort
joined 2026-03-31) don't have it yet and are excluded. This will resolve
itself as more months of breakdown data accumulate and origin dates can move
later.

Per-vehicle RUL-style output: `outputs/14_survival_rul_telemetry_relevant_*.csv`
— median days to next telemetry-relevant breakdown, and probability within
30/90 days, per vehicle.

**Exploratory: per-fault-type survival ("which fault, in what window," one
model).** Everything above tells you either *which* fault (`dtc_forecast.py`)
or *when* (this file, but only for a merged HV/Battery+AC/Cooling+Electrical
bucket) — never both for the same vehicle. The natural next step is a
survival model per individual category. Ran it anyway, expecting it to be
underpowered, and reported honestly:

| Category alone | Events | Physics concordance (no CV) | Verdict |
|---|---|---|---|
| HV/Battery | 9 | 0.600 | Too few events, inconclusive (§10B main table) |
| AC/Cooling | 5 | 0.636 | Too few events to trust — n=5 makes this number nearly meaningless |
| Electrical/ITMS | 14 | 0.462 | Below chance, and still too few events to cross-validate |

All three fall under the 15-event cross-validation gate, so none produced a
per-vehicle output file or got wired into the Fleet Risk Report. This is a
clean confirmation of what §10B already said: splitting further to answer
"which fault + when" together needs each category's event count to grow
first — it is not a modelling problem to solve today. Re-run this once a few
more months of breakdown data land; Electrical/ITMS at 14 is closest to
the 15-event gate and the first one likely to clear it.

---

## 10C. Real breakdown + survival scores folded into the Fleet Risk Report

`export_fleet_report.py`'s **Vehicle Watchlist** now carries the real
breakdown/survival data alongside the DTC-based risk score, instead of that
data sitting only in standalone CSVs:

- **Real Breakdowns Logged (5mo)**, **Days Since Last Real Breakdown**,
  **Total Downtime Logged (hrs)** — plain aggregates from the 251-incident
  depot log (§10A), merged on plate number (247/251 rows matched; the
  remaining 4 are non-standard plate formats/depot-only entries).
- **P(breakdown ≤ 30d)**, **P(breakdown ≤ 90d)**, **Median Days to
  Breakdown** — the validated survival-model output (§10B, telemetry-relevant
  config, concordance 0.646). Populated for 92 of 247 vehicles only — the
  rest are blank because they lack 30 days of pre-origin telemetry, **not**
  because they're low-risk. The Read Me sheet says this explicitly so it
  can't be misread as "low risk = blank."
- **Urgency recency bump:** a real breakdown logged within the last 14 days
  now bumps that vehicle's Urgency to at least "Inspect this week" (never
  downgrades, never overrides an existing "ACT NOW" from a safety-critical
  DTC) and is prepended to Recommended Action — a real breakdown is ground
  truth and outranks a telemetry inference. 17 vehicles picked up this bump
  on the current data.

A sixth sheet, **Breakdown History**, was added mirroring the existing Fault
History sheet — the full 251-row depot log (vehicle, date, depot, category,
complaint, action taken, downtime, status) — since a fault-code history and a
physical-breakdown history are genuinely different records (most mechanical
faults, e.g. tyre punctures or steering jams, have no DTC at all).

Regenerate with `python export_fleet_report.py` after re-running
`breakdown_ingest.py` / `survival_model.py`; it degrades gracefully (prints a
`[skip]` and leaves the new columns blank) if either upstream file is
missing.

---

## 10D. A second, denser event stream — Critical DTC survival (`survival_model.py`)

§10B's best result (concordance 0.646) rests on 23 events — real, but thin,
and the whole reason §11.1 lists more months of breakdown data as the top
priority. `dtc_summary.csv` separately has 253 Critical-severity rows across
94 vehicles (all `system=BMS` — confirmed by checking, not assumed — the same
electrical/thermal-visible category §10B had to restrict the breakdown log to
by hand). Treating a vehicle's **first Critical DTC** as the event asks the
identical concordance question against **~4x the events**, on `dtc_summary.csv`'s
own clock (origin 2026-05-30, horizon 2026-08-11 — not the breakdown log's
clock, which starts on a different date because it's a different source
system) rather than the breakdown log's.

| Event definition | Events / vehicles | Best concordance | Verdict |
|---|---|---|---|
| Critical DTC, first occurrence (NEW) | **88 / 224** | **0.632 (Random Survival Forest)**, Cox PH 0.624 | **Corroborates §10B** — both models cross-validate cleanly at this n, unlike every breakdown-log split except the main one |
| *(for comparison)* Telemetry-relevant breakdown (§10B) | 23 / 92 | 0.646 (RSF) | First positive result, but only 23 events |

**This is a genuine second check on the 0.646 result, not a replacement for
it.** An ECU fault code is not a confirmed repair the way a breakdown-log row
is — some Critical DTCs self-clear without a mechanic ever attending — so a
0.632 concordance on 88 DTC-defined events landing in the same range as 0.646
on 23 breakdown-defined events is corroborating evidence, not a stronger
finding replacing the original. Both Cox PH *and* RSF clear chance
meaningfully here (0.624 and 0.632), and with 88 events the 5-fold CV no
longer needs the small-sample skip-and-report-physics-only fallback every
other survival split in this project has needed.

Per-vehicle output: `outputs/25_survival_rul_critical_dtc_first_occurrence____denser_.csv`
(median days to first Critical DTC, P within 30d/90d) — not yet wired into
`export_fleet_report.py`; the telemetry-relevant breakdown stream (§10B)
remains the one shown in the Fleet Risk Report, since a real breakdown is
still the more actionable ground truth for a depot to act on.

---

## 11. What's next — prioritised

### 11.1 Immediate

1. ~~Recalibrate `alarm_index.py`'s weights against real DTC data~~ **DONE**
   this session — `recalibrate_weights.py`, weights now v2 (§6.3). Surfaced a
   real caveat in the process: SOC imbalance is 93.5% zero-inflated, and now
   that it carries the dominant weight, percentile ranking on it is closer to
   binary than graded. **Next:** fix the zero-inflation handling (rank only
   among nonzero vehicles, or add a minimum effect-size gate) before trusting
   the exact ordering below the top few vehicles. `pack_asym_magnitude` (§9D)
   is a plausible candidate for this fix — a vehicle with small-but-consistent
   inter-pack divergence can read as a "zero" under a fleet threshold on
   `soc_spread_p95` but show up clearly on the self-referencing pack-asymmetry
   score — but it has only been added to `dtc_forecast.py` so far, not wired
   into `alarm_index.py`'s weighting.
2. **Extend the DTC-propensity result properly** (§9) — bootstrap CIs, and
   repeat across 3–4 feature/target window splits the way `vehicle_risk.py`'s
   physics-vs-learned comparison was validated. One window is one data point.
3. ~~Get real breakdown/downtime data~~ **DONE** this session — 12 depot logs
   consolidated (§10A), and a genuine survival model built on it (§10B).
   Random Survival Forest reaches concordance 0.646 on telemetry-relevant
   breakdowns (n=23 events) — the first positive survival result in the
   project. **Next: get more months of this data.** Every number in §10A/§10B
   is constrained by small n (23 events, 9 for the tightest category) — this
   is the single highest-leverage ask now, more valuable than any further
   modelling on what exists today.
4. ~~Fold real breakdown history + survival scores into the Fleet Risk
   Report~~ **DONE** this session (§10C) — Vehicle Watchlist now shows real
   breakdown counts/downtime and the validated 92-vehicle survival
   probabilities, with a ground-truth urgency bump when a real breakdown is
   recent. Still open: **field-validate**, now easier to justify with real
   precedent — give the depot the top-10 of
   `outputs/14_survival_rul_telemetry_relevant_*.csv` plus the top-20 of
   `07_alarm_index.csv` plus 10 random controls, **blind**. Record what's found.
   Doubles as the fastest way to grow the event count in item 3.
5. ~~Investigate the 98%-of-fleet motor overheat code (90.91)~~ **Progressed**
   this session — `mcu_features.py` (§4.5) brought in real motor/controller
   telemetry for the first time, `dtc_precursor.py` (§9C) found a retrospective
   thermal/SOH precursor signature shared with the battery-side findings, and
   MCU temperature/dose features are now candidate inputs to `dtc_forecast.py`
   (§9D) — `mcu_motor_arr_dose_rate_p95` reached the top-10 feature list for
   the best-forecasting BMS target. **Still open:** the exposure thresholds
   (`MOTOR_OVERHEAT_C`, `MCU_OVERHEAT_C`) are uncalibrated placeholders (§4.5),
   and code 90.91 itself remains excluded as a *target* (still ~98% positive
   rate, no discriminative power) — MCU telemetry helps forecast *BMS* faults
   now, but a genuine forward forecast *of motor overheat itself* still
   doesn't exist, and won't until either the base rate changes or a continuous
   severity target (analogous to `dtc_propensity.py`'s weighted-burden
   regression) is built for it specifically.
6. ~~Add a second, denser survival event stream~~ **DONE** this session
   (§10D) — first Critical DTC as the event, 88/224 vehicles vs. the
   breakdown log's 23/92, landing at concordance 0.632 (RSF) / 0.624 (Cox
   PH), corroborating §10B's 0.646. **Still open:** not yet wired into
   `export_fleet_report.py`, and calibration (item below) hasn't been checked
   against it.
7. ~~Calibrate `dtc_forecast.py`'s scores into probabilities~~ **DONE** this
   session (§9D) — out-of-fold isotonic regression, reported honestly: helps
   for 1 of 5 targets, makes it worse for 3, roughly a wash for the last. At
   ~230 vehicles / 5-fold CV, the calibrator itself is data-starved. **Next:**
   worth re-checking with a coarser calibration (e.g. binned/Platt) that needs
   fewer degrees of freedom, or simply re-evaluating once vehicle count or DTC
   history grows.
8. **Rebuild `daily_features_s3.parquet` on a less memory-constrained
   machine** — the pack-asymmetry rebuild (§9D) dropped 2 of 182
   day-partitions to `MemoryError` under 8 parallel workers (`2026-05-27`,
   inside the §9A/§9D forecast feature window, and `2026-06-15`, outside it).
   Harmless in aggregate (one fewer day per affected vehicle, already
   reflected in the current numbers) but worth recovering for completeness.

### 11.2 Data asks

1. **Re-pull DTC data periodically** — retention behaviour (rolling window vs.
   hard start date) is not yet established; the earliest available day moved
   between sessions.
2. **Confirm ambient temperature is being used everywhere it should be** — it
   now exists (`ambient_nagpur.csv`) but is only wired into `vehicle_risk.py`
   and `alarm_index.py`'s `temp_above_ambient` feature, not into the day-level
   ticket models in `phase2_eval.py`.
3. **Transmitted resolution** (0.1 V pack / 1 mV cell / 0.1 °C) — telematics
   config change, not hardware. Gate to any electrochemical modelling.
4. **Pack serial numbers** — 100% null. Packs can swap between vehicles
   undetected; pack-level lifecycle tracking is impossible without this.

### 11.3 What not to do

More feature engineering on the maintenance-ticket target. Six evaluations
against it landed on the same ceiling regardless of feature richness (§6.1) —
the constraint there is the label, not the model. Effort belongs on the DTC
target now, where there is finally room to move.

---

## 12. Context worth keeping

### 12.1 The reframe that made propensity ranking work

Early day-level models asked "will this vehicle have a ticket in the next 14
days" over 31,539 noisy vehicle-days — dominated by whether an inspector was
on shift, not by the battery. `vehicle_risk.py` reframed to vehicle-level:
"which vehicles accumulate the most failure propensity over a period" — 250
samples, each an average over ~120 days, far lower variance, and insensitive
to *when* within a period a ticket happened to be filed.

### 12.2 The value case

Valued as breakdown-prevention, this doesn't clearly pay — ~1,500 logged
downtime hours/year at a median of 1 hour per event. Valued as
**battery-pack life protection**, it does: lifetime thermal-dose quartiles
show a 3.7x spread in ticket rate (0.63 → 2.32 events/100 days, Spearman
0.342). At 250 vehicles × 3 packs ≈ 750 packs, roughly ₹15L each over an
8-year life, a 5% life extension is on the order of ₹50L/year — the ranking
already achievable today is sufficient to pursue this; it does not require
day-level failure prediction to be worth deploying.

---

## 13. Glossary

### Battery and vehicle

| Term | Meaning |
|---|---|
| **BMS** | Battery Management System. |
| **MCU** | Motor Control Unit — the motor's controller. `mcu_temperature` is the controller's own temperature, distinct from `motor_temperature` (the winding). |
| **SOC / SOH / DOD** | State of Charge (0–100%) / State of Health (capacity vs. new) / Depth of Discharge. |
| **Pack A / B / C** | Three independent battery packs per bus, each with its own telemetry — enables pack-to-pack divergence analysis. |
| **Cell delta** | Spread between highest and lowest cell voltage in a pack. |
| **DTC** | Diagnostic Trouble Code — a fault raised by the vehicle's own ECU. Independent of anything we compute. |
| **HVIL** | High Voltage Interlock Loop — safety circuit for a disconnected HV connector. |
| **Contactor** | HV relay connecting a pack; "adhesion fault" means it's stuck closed. |
| **BCS** | Battery Cooling System. |
| **Coolant ΔT** | Outlet minus inlet coolant temperature — direct heat-rejection measure. |
| **Insulation resistance** | HV-to-chassis resistance. `1200` here is a sentinel ("not measuring"), not a reading (§10.3). |
| **DCIR** | Direct Current Internal Resistance — rises with age. Not computable here (§10.1). |
| **ICA / DVA** | Incremental Capacity / Differential Voltage Analysis. Needs ~1 mV/cell; we have 4.81. |
| **Arrhenius** | Kinetics relation: reaction (here, degradation) rate rises with temperature. Basis of the thermal-dose weighting. |

### Data engineering

| Term | Meaning |
|---|---|
| **Parquet** | Columnar file format — read only the columns you need. |
| **Hive partitioning** | Encoding a key in the folder path (`event_date=2026-03-01/`). |
| **Sentinel value** | A magic number meaning "no data", not a real measurement. |
| **Quantisation** | Measurement step size — pack voltage arrives in 1 V steps. |
| **Magic bytes** | File-type signature in a file's first bytes; used because Athena writes Parquet with no extension. |
| **Vehicle-day** | One row per vehicle per calendar day, our unit of analysis. |
| **Episode vs. raw event** | A collapsed run of a repeating fault vs. every individual re-fire. The events-summary endpoint (§4.4) collapses server-side, with the chunk-width caveat noted there. |

### Modelling and statistics

| Term | Meaning |
|---|---|
| **Baseline** | A deliberately simple reference a real model must beat. Beating a baseline is the only evidence a model is worth anything. |
| **AUC (ROC-AUC)** | P(random positive scores above random negative). 0.5 = coin flip. Below 0.5 = the feature points the wrong way. |
| **Precision@k / Lift@k** | Of the top *k* flagged, the fraction that were real / how many times better than random. The operational metrics. |
| **Spearman correlation** | Rank correlation, −1 to +1 — used because we care about *ordering* vehicles, not exact values. |
| **Out-of-fold (OOF)** | A prediction made by a model that never saw that row in training. |
| **GroupKFold** | Cross-validation split by *vehicle*, so no vehicle appears in both train and test. |
| **Leakage** | Future or answer information sneaking into features. A random split on day-level data leaks (consecutive vehicle-days are nearly identical) and returns a fake AUC ≈0.95. |
| **Confound** | A variable correlated with both feature and outcome, faking signal. `hours_logged` is ours — excluded. |
| **Censoring** | Outcomes unobserved for reasons unrelated to the outcome itself — recent tickets lacking RCA because nobody has triaged them yet, not because nothing happened. |
| **Circularity** | Training on a label that is a deterministic function of your own features — the reason auto-generated tickets are never a training target here. |
| **Persistence baseline** | "What happened before will happen again" — beat our model on forward alarm burden, 0.606 vs. 0.526. |
| **Variance-limited** | A model has more free parameters than the data can constrain, so it fits noise — why simple models kept winning until §9. |
| **Concurrent vs. forward validity** | Whether a check compares against overlapping-in-time data (§7) or strictly-later data (§9). Forward is the stronger claim. |
| **Case-crossover** | A design where each subject serves as its own control — a "lead-in" window before a known event is compared to that same subject's own quiet-period baseline, not to other vehicles. Removes the "some buses just run hot always" confound. Used in §9C; explicitly retrospective, not a forward-validity check. |

---

## 14. Security note

An earlier version of the DTC tooling (`dtc_script.py`, now deleted) had a
live bearer token hardcoded inside a OneDrive-synced folder. It has been
replaced by `TRANSVOLT_WEBHOOK_TOKEN` environment-variable usage throughout.
**That token, and any AWS credentials that were pasted into a chat session
during this project's development, should be rotated** if that has not
already happened — treat anything that touched a chat transcript as
compromised regardless of where it currently lives.
