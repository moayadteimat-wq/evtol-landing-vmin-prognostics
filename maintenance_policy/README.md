# Paper B — policy value vs forecast accuracy

Decision-layer experiment built on `../forecasts/forecasts.csv` (frozen Paper A LOCO forecasts, 11 Oct 2026). All runs reported in Paper B finished 12 Oct 2026; nothing here needs re-running to use the tables.

## Files
- `forecast_env.py` — `ForecastReplayEnv` (Gymnasium). One real cell per episode, replayed mission by mission from `forecasts.csv`.
  State (7-dim, scaled): `[(f10−Vth)·5, (f25−Vth)·5, (f50−Vth)·5, hw90_25·5, (v_t−Vth)·5, soh/100, t/2500]` with Vth = 2.55 V.
  Actions: 0 = continue, 1 = retire. Maintenance window `delay` (default 10 missions) between the retire decision and removal.
  Forecast noise sigma (mV, Gaussian, per step) is the experiment variable. Outcome accounting C_fail : c_life : C_FA (missed functional failure : each discarded remaining mission : retiring a cell that never fails), default 100 : 1 : 10.
- `policies.py` — `ThresholdPolicy` (thesis rule: retire when any forecast at K = {10, 25, 50} falls below V_alarm = 2.60 V), `SOHPolicy` (80 %, 85 %), `RLPolicy` (stable-baselines3 wrapper), `run_episode`, `summarise` (detected / late / missed / false alarms / median lead / life discarded / cost).
- `fqi_policy.py` — offline fitted Q-iteration on the logged transitions of the 21 training cells (HistGradientBoostingRegressor, 25 iterations, gamma = 1), evaluated LOCO on the held-out cell.
- `run_paperB.py` — driver. `--mode nolearn|quick|full`, `--agent fqi|ppo|both`, `--model gru|xgb`, `--cfail`, `--cfa`, `--delay`, `--sigmas`, `--seeds`, `--steps` (PPO).
- `make_figs_paperB.py` — Fig. 3 (cost vs sigma) and Fig. 4 (per-cell lead) → `results/paperB_fig3_*.png/pdf`, `paperB_fig4_*.png/pdf`.
- `run_overnight.ps1`, `run_sensitivity.ps1`, `run_sens3.ps1` — the exact command chains that produced `results/`.
- `smoke_test.py` — smoke test of the FQI loop on two folds.

## Results folder
`percell_<run>.csv` (one row per sigma × policy × seed × cell), `summary_<run>.csv` (fleet metrics per sigma × policy × seed), `config_<run>.json`, run logs. Run names encode the settings, e.g. `full_gru_cf100_cfa10_d10_fqi` = full mode, GRU forecasts, C_fail 100, C_FA 10, delay 10, FQI agent.
`TABLE_policy_vs_sigma_3seed.csv` is the aggregated 3-seed table printed in Paper B (Tables 5–6). `TABLE_cost_sensitivity.csv` is an older seed-0-only version, superseded.

## Validation against the thesis
`--mode nolearn`, sigma = 0, GRU forecasts, threshold 2.60 V, delay 10: 15 of 16 failures detected, 0 false alarms, median lead 55 missions, 7.9 % of remaining life discarded — identical to thesis Table 5.4. VAH27 (lead 7 < delay) is the one missed cell.

## Headline numbers (3 seeds unless stated)
- C_fail = 100: threshold 2.60 detects 15/15/15/16 at sigma = 0/10/20/40 mV with 0/1/2/2 false alarms, cost 1053/1183/1438/2390; FQI 11.0/12.0/13.0/13.3 detected, 0/0.7/0.7/0 false alarms, cost 1051/971/1113/1024.
- C_fail = 500 and 1000: FQI detects 14–15 but always retires the same three healthy cells (VAH10, VAH15, VAH30) and is never cheaper than the threshold rule; VAH27 is missed by FQI in every seed at C_fail ≤ 500.
- C_FA = 50 (1 seed): FQI 12/14/12/12, threshold 15/15/15/16.
- delay = 0 variant: threshold 15 + 1 late; FQI 11 + 5 late.
- PPO (60k steps per fold, 44 folds): never retires → 0/16 detected (documented negative result: the retire action is catastrophic early in life, so an on-policy learner never explores it).

## Notes
- The synthetic-SOH RL framework in `Downloads/evtol_battery_maintenance` (PPO/DQN/SAC on a simulated degradation model) is **not** used here; only its PPO hyper-parameters were reused as the starting configuration.
- Python 3.13, CPU only; see `../requirements.txt`. The full FQI run takes about 1–2 h on a laptop.
