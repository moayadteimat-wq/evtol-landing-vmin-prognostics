# 14_paircell_test.py - per-cell paired significance test (GRU/LSTM vs XGBoost).
# Uses seqmodel_preds.parquet (seed-0 per-cell preds, matched anchor set).
# For each held-out cell we compute MAE per model, then pair RNN vs XGB across the 22 cells:
#   - win count (cells where RNN beats XGB)
#   - mean / median per-cell delta (xgb_mae - rnn_mae); >0 => RNN better
#   - Wilcoxon signed-rank (two-sided + one-sided 'RNN better')
#   - sign test (binomial, one-sided 'RNN wins on > half the cells')
# NOTE: seed 0 only. At k=25 seed-0 GRU (17.88) is the WORST of its 3 seeds -> conservative.
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, binomtest
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
HOR = [1, 10, 25, 50, 100]

# per-cell, per-model, per-horizon MAE (mV)
P["ae"] = (P["y_pred"] - P["y_true"]).abs() * 1000
percell = P.groupby(["model", "k", "cell"])["ae"].mean().reset_index().rename(columns={"ae": "MAE"})
percell.to_csv(BASE / "paircell_mae.csv", index=False)

rows = []
for rnn in ["gru", "lstm"]:
    for k in HOR:
        a = percell[(percell["model"] == rnn) & (percell["k"] == k)].set_index("cell")["MAE"]
        b = percell[(percell["model"] == "xgb_lka") & (percell["k"] == k)].set_index("cell")["MAE"]
        common = sorted(set(a.index) & set(b.index))
        a = a.loc[common].to_numpy()
        b = b.loc[common].to_numpy()
        delta = b - a                      # >0 => RNN better on that cell
        wins = int((delta > 0).sum())
        n = len(common)
        # Wilcoxon (paired). two-sided + one-sided (RNN better => delta>0 => 'greater')
        try:
            w_two = wilcoxon(a, b, alternative="two-sided").pvalue
            w_one = wilcoxon(a, b, alternative="less").pvalue   # H1: a < b  (RNN MAE < XGB MAE)
        except ValueError:
            w_two = w_one = np.nan
        sign_p = binomtest(wins, n, 0.5, alternative="greater").pvalue
        rows.append(dict(rnn=rnn, k=k, n_cells=n, rnn_wins=wins,
                         mean_delta=round(float(delta.mean()), 2),
                         median_delta=round(float(np.median(delta)), 2),
                         wilcoxon_two=round(float(w_two), 4),
                         wilcoxon_one_rnnbetter=round(float(w_one), 4),
                         sign_test_one=round(float(sign_p), 4)))

R = pd.DataFrame(rows)
R.to_csv(BASE / "paircell_test.csv", index=False)

print("=== PER-CELL PAIRED TEST (seed 0, n=22 held-out cells) ===")
print("delta = XGB_MAE - RNN_MAE per cell (POSITIVE = RNN better)\n")
for rnn in ["gru", "lstm"]:
    print(f"--- {rnn.upper()} vs XGBoost ---")
    sub = R[R["rnn"] == rnn]
    print(f"{'k':>4}{'wins/22':>9}{'mean_d':>8}{'med_d':>7}{'wilcox_2s':>11}{'wilcox_better':>14}{'sign_p':>8}")
    for _, r in sub.iterrows():
        print(f"{int(r['k']):>4}{str(int(r['rnn_wins']))+'/'+str(int(r['n_cells'])):>9}"
              f"{r['mean_delta']:>8}{r['median_delta']:>7}{r['wilcoxon_two']:>11}"
              f"{r['wilcoxon_one_rnnbetter']:>14}{r['sign_test_one']:>8}")
    print()
print("Interpretation: a win is SIGNIFICANT & BROAD if wins/22 is high AND p<0.05.")
print("Saved: paircell_test.csv, paircell_mae.csv")
