# Landing-voltage prognostics and maintenance decisions for eVTOL lithium-ion batteries

Code, frozen result tables, forecasts and figures behind two companion papers derived from the MSc thesis
*Machine Learning-Based Predictive Model for Lithium-Ion Battery Discharge Behavior Under High-Demand Operating
Conditions in eVTOL Applications* (The Hashemite University, 2026).

| | Paper | Target journal |
|---|---|---|
| **A** | *Forecasting landing voltage minimum instead of capacity-based state of health: multi-horizon prognostics of lithium-ion cells under eVTOL duty cycles* | *Journal of Energy Storage* |
| **B** | *From landing-voltage forecasts to retirement decisions: policy value versus forecast accuracy for eVTOL battery maintenance* | *Reliability Engineering & System Safety* (in preparation) |

Every number printed in either paper traces to a file in `results/`, `forecasts/` or `figures/`; `ASSET_MANIFEST.md`
lists each file with the script that produced it, where it is cited and its SHA-256.

## Data

Raw data: A. Bills, S. Sripad, L. Fredericks, M. Guttenberg, D. Charles, E. Frank, V. Viswanathan, *A battery dataset
for electric vertical takeoff and landing aircraft*, Sci. Data 10 (2023) 344, https://doi.org/10.1038/s41597-023-02180-5
— figshare https://doi.org/10.1184/R1/14226830.v2 (CC BY 4.0). 22 Sony-Murata US18650VTC6 cells, 21,392 eVTOL
missions. The raw files are not redistributed here (see `data/raw/README.md`).

What this repository adds:

- a physics-based reconstruction of missions and reference tests from the current waveform (the tester's cycle
  counters are faulty in five cells);
- the per-mission **landing voltage minimum** as the prognostic target, with functional end of life at 2.55 V;
- leave-one-cell-out (LOCO) forecasts 1–100 missions ahead (gradient boosting, LSTM, GRU), leave-one-protocol-out
  generalisation, TreeSHAP attribution and split-conformal prediction intervals;
- `forecasts/forecasts.csv`, the frozen interface between the prognostic models (Paper A) and the maintenance
  decision experiments (Paper B).

## Layout

```
prognostics/        Paper A pipeline: 01–07 data audit and reconstruction, 08 fleet table, 09–18 forecasting models,
                    19 functional RUL and alarm lead time, 24–25 figures, fig1/fig2/figS1 paper figures,
                    build_forecasts.py; config.py sets DATA_DIR / WORK_DIR
results/            frozen result tables (CSV/JSON), the per-mission modelling table (parquet) and model predictions
forecasts/          forecasts.csv / .parquet (95,631 rows) + column glossary
figures/            Paper A figures, PNG 300 dpi + vector PDF
data/raw/           place the public dataset here (README inside)
maintenance_policy/ Paper B: decision_layer/ (alarm rule, out-of-sample threshold selection, sensitivity, cost analysis,
                    decision-methodology figure), Gymnasium replay environment, threshold rule, offline fitted-Q policy,
                    PPO baseline, run_all.ps1, results/
```

## Reproducing Paper A

```
pip install -r requirements.txt
set THESIS_DATA_DIR=<folder with VAHxx.csv>      # default: data/raw
set THESIS_WORK_DIR=<output folder>               # default: results  (the shipped frozen tables live there)
cd prognostics
python 01_explore_vah01.py          # ... through 19_functional_rul.py, in numeric order
python 24_fig_model_comparison.py
python 25_fig_lopo_and_conformal.py
python fig1_vah01_mission_cycle.py
python fig2_fleet_vmin_by_group.py
python figS1_conformal_calibration.py
python build_forecasts.py
```
Scripts 02–04 read the full raw dataset (15.3 million rows); 12 and 13 train recurrent networks on CPU (about
1–2 h each). All other scripts run in seconds from the shipped tables. Python 3.11+ (developed on 3.13).

## Reproducing Paper B

```
cd maintenance_policy/decision_layer
python 20_decision_framework.py      # ... through 23_cost_analysis.py: alarm rule, threshold selection, sensitivity, cost
cd ..
python smoke_test.py                 # 2–3 min: environment + policy + data file work together
powershell -File .\run_all.ps1       # the full learned-policy experiment chain (6–8 h on a 4-core CPU)
```
`run_paperB.py` options: `--mode nolearn|quick|full`, `--agent fqi|ppo`, `--model gru|xgb` (which forecast column the
policy sees), `--cfail`, `--cfa` (outcome accounting C_fail : c_life : C_FA, default 100 : 1 : 10), `--delay`
(missions between the retire decision and removal; 10 = maintenance window), `--sigmas`, `--seeds`. Outputs:
`results/percell_<run>.csv`, `summary_<run>.csv`, `config_<run>.json`; `results/TABLE_policy_vs_sigma_3seed.csv`
is the aggregated table printed in Paper B. With sigma = 0 the threshold rule at 2.60 V reproduces the thesis
decision layer exactly (15 of 16 failures detected, 0 false alarms, median lead 55 missions).

## `forecasts/forecasts.csv`

One row per (cell, anchor mission `mission_idx`, horizon `k ∈ {1, 10, 25, 50, 100}`), LOCO throughout.

| column | meaning |
|---|---|
| `y_pred_gru`, `y_pred_xgb` | forecast of landing V<sub>min</sub> (V) at `mission_idx + k`, made at `mission_idx` |
| `y_true` | observed landing V<sub>min</sub> at `target_mission` |
| `halfwidth80_V`, `halfwidth90_V`, `halfwidth95_V` | split-conformal interval half-width per horizon |
| `land_vmin`, `soh_pct` | observed state at the anchor mission |
| `amb_C`, `chg_C`, `eoc_V`, `cruise_s_nom`, `p_scale`, `group` | protocol covariates and protocol group |
| `eol_mission`, `reaches_eol` | first clean mission with landing V<sub>min</sub> ≤ 2.55 V (NaN / 0 if never reached) |

## Key results

- Capacity-based state of health correlates with landing V<sub>min</sub> at ρ = 0.43 across the fleet; cell VAH07
  failed functionally at 99.9 % SOH (mission 226).
- LOCO MAE at k = 10 / 25 / 50 / 100: GRU 12.2 / 17.3 / 20.2 / 34.8 mV; XGBoost 16.2 / 18.6 / 19.7 / 29.2 mV;
  persistence 16.4 / 20.9 / 26.6 / 48.2 mV (`results/ch42_results_table.csv`).
- Leave-one-protocol-out: generalises in 5 of 6 regimes; fails for an unseen discharge-power level
  (`results/lopo_by_protocol.csv`).
- Conformal coverage within 1–2 points of nominal at every horizon; 59 % on VAH07 at k = 25
  (`results/conformal_summary.csv`, `conformal_percell.csv`).

## Citing

Please cite the paper(s) and the Zenodo record of this repository (DOI minted on the first release; see
`CITATION.cff`). Cite the raw data as Bills et al. (2023).

## Licence

Code: MIT. Derived data tables, forecasts and figures: CC BY 4.0 (see `LICENSE`).

## Contact

Moayad H. S. Al-Teimat — Department of Industrial Engineering, The Hashemite University, Zarqa, Jordan —
moayadteimat@gmail.com
