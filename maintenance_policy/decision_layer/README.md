# decision_layer

The alarm rule and its evaluation (Paper B Sections 3-4, Tables 1-3, Figs. 1-2), computed from the frozen LOCO
predictions in `../../results/seqmodel_preds.parquet` and the per-mission tables.

| Script | Produces |
|---|---|
| `20_decision_framework.py` | threshold sweep of the multi-horizon alarm (`decision_sweep.csv`), recommended operating point (`decision_optimal_policy.csv`), operating-curve figure (Fig. 1) |
| `21_threshold_loo_selection.py` | out-of-sample (leave-one-cell-out) selection of the alarm threshold (`ra_loo_threshold.csv`) |
| `22_sensitivity_and_leadtime.py` | sensitivity to the functional-failure threshold (`threshold_sensitivity.csv`), per-cell lead time (`leadtime_percell.csv`), `decision_summary.json` |
| `23_cost_analysis.py` | two-sided cost of the alarm threshold (`cost_twosided.csv`, `cost_summary.json`) |
| `27_fig_decision_flowchart.py` | decision-support methodology figure (Fig. 2) |

Run in numeric order from this folder (`python 20_decision_framework.py` ...). Outputs go to `WORK_DIR`
(default `../../results`, which already holds the frozen versions).
