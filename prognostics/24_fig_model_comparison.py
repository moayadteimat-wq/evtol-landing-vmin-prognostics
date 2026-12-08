# 24_fig_model_comparison.py - Ch4.2 thesis table + figures from the VALIDATED numbers.
# Outputs (to figures/):
#   ch42_results_table.csv            - main results table (MAE mV by model x horizon)
#   ch42_fig1_model_comparison.png    - (a) MAE vs horizon  (b) per-cell MAE @k=10 (GRU vs XGB)
#   ch42_fig2_vah07_case.png          - VAH07 k=10 forecast: actual vs GRU vs XGB (safety case)
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
HOR = [1, 10, 25, 50, 100]
THR = 2.55  # working violation threshold

# ---------- load validated numbers ----------
seed = pd.read_csv(BASE / "rnn_seed_summary.csv")          # gru/lstm 3-seed mean/std
res = pd.read_csv(BASE / "residual_xgb_results.csv")        # k,n,resxgb,absxgb,gru,pers
res = res.rename(columns={res.columns[0]: "k"}).set_index("k")
def srow(m): return {k: float(seed[(seed.model == m) & (seed.k == k)]["mean_MAE"].iloc[0]) for k in HOR}
def sstd(m): return {k: float(seed[(seed.model == m) & (seed.k == k)]["std_MAE"].iloc[0]) for k in HOR}
gru, gru_s = srow("gru"), sstd("gru")
lstm, lstm_s = srow("lstm"), sstd("lstm")
pers = {k: float(res.loc[k, "pers_MAE"]) for k in HOR}
xgb_a = {k: float(res.loc[k, "absxgb_MAE"]) for k in HOR}
xgb_r = {k: float(res.loc[k, "resxgb_MAE"]) for k in HOR}

# ---------- results table ----------
def cell(m, k, s=None):
    return f"{m[k]:.2f}" + (f" ± {s[k]:.2f}" if s else "")
tbl = pd.DataFrame({
    "Model": ["Persistence (no-skill)", "XGBoost — absolute", "XGBoost — residual",
              "GRU (seq, residual)", "LSTM (seq, residual)"],
    **{f"k={k}": [cell(pers, k), cell(xgb_a, k), cell(xgb_r, k),
                  cell(gru, k, gru_s), cell(lstm, k, lstm_s)] for k in HOR}
})
tbl.to_csv(FIG / "ch42_results_table.csv", index=False)
# also a "best per horizon" helper (numeric means)
means = {"Persistence": pers, "XGBoost-abs": xgb_a, "XGBoost-res": xgb_r, "GRU": gru, "LSTM": lstm}
best = {k: min(means, key=lambda m: means[m][k]) for k in HOR}
print("=== Ch4.2 results table (MAE in mV; lower is better) ===")
print(tbl.to_string(index=False))
print("\nBest model per horizon (lowest mean MAE):", best)
print("Skill vs persistence at k=10: GRU", round(1 - gru[10] / pers[10], 3),
      "| XGB-res", round(1 - xgb_r[10] / pers[10], 3), "| XGB-abs", round(1 - xgb_a[10] / pers[10], 3))

# ================= FIGURE 1 =================
C = {"pers": "#9aa0a6", "xgba": "#e8710a", "xgbr": "#f9ab55", "gru": "#1a73e8", "lstm": "#188038"}
fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.0))

# Panel A: MAE vs horizon
x = np.array(HOR)
axA.plot(x, [pers[k] for k in HOR], "o--", color=C["pers"], lw=1.8, label="Persistence")
axA.plot(x, [xgb_a[k] for k in HOR], "s-", color=C["xgba"], lw=2.0, label="XGBoost (absolute)")
axA.plot(x, [xgb_r[k] for k in HOR], "D:", color=C["xgbr"], lw=1.8, label="XGBoost (residual)")
gm = np.array([gru[k] for k in HOR]); gs = np.array([gru_s[k] for k in HOR])
lm = np.array([lstm[k] for k in HOR]); ls = np.array([lstm_s[k] for k in HOR])
axA.plot(x, gm, "o-", color=C["gru"], lw=2.4, label="GRU (3-seed)")
axA.fill_between(x, gm - gs, gm + gs, color=C["gru"], alpha=0.18)
axA.plot(x, lm, "^-", color=C["lstm"], lw=1.8, label="LSTM (3-seed)")
axA.fill_between(x, lm - ls, lm + ls, color=C["lstm"], alpha=0.12)
axA.set_xscale("log"); axA.set_xticks(HOR); axA.set_xticklabels(HOR)
axA.set_xlabel("Forecast horizon  k  (missions ahead)")
axA.set_ylabel("Landing $V_{min}$  MAE  (mV)")
axA.set_title("(a) Multi-horizon LOCO accuracy")
axA.grid(alpha=0.25); axA.legend(fontsize=8, framealpha=0.9)
axA.annotate("GRU best\n(-24% vs XGB)", xy=(10, gru[10]), xytext=(13, 9.5),
             fontsize=8, color=C["gru"], arrowprops=dict(arrowstyle="->", color=C["gru"]))
axA.annotate("XGBoost best", xy=(100, xgb_a[100]), xytext=(33, 31),
             fontsize=8, color=C["xgba"], arrowprops=dict(arrowstyle="->", color=C["xgba"]))

# Panel B: per-cell MAE @k=10, GRU vs XGB-abs, sorted by XGB (hardest on top)
pc = pd.read_csv(BASE / "paircell_mae.csv")
g10 = pc[(pc.model == "gru") & (pc.k == 10)].set_index("cell")["MAE"]
x10 = pc[(pc.model == "xgb_lka") & (pc.k == 10)].set_index("cell")["MAE"]
common = sorted(set(g10.index) & set(x10.index), key=lambda c: x10[c])  # ascending -> hardest at top (barh)
yp = np.arange(len(common)); hh = 0.4
axB.barh(yp + hh/2, [x10[c] for c in common], height=hh, color=C["xgba"], label="XGBoost (absolute)")
axB.barh(yp - hh/2, [g10[c] for c in common], height=hh, color=C["gru"], label="GRU")
axB.set_yticks(yp); axB.set_yticklabels(common, fontsize=7)
for c in ["VAH07", "VAH12", "VAH11"]:
    if c in common:
        axB.get_yticklabels()[common.index(c)].set_color("crimson")
        axB.get_yticklabels()[common.index(c)].set_fontweight("bold")
axB.set_xlabel("Landing $V_{min}$  MAE  (mV)  @ k=10")
axB.set_title("(b) Per-cell error @ k=10  (GRU vs XGBoost)")
axB.legend(fontsize=8, loc="lower right"); axB.grid(alpha=0.2, axis="x")
fig.tight_layout(); fig.savefig(FIG / "ch42_fig1_model_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ================= FIGURE 2: VAH07 case =================
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
v = P[(P.cell == "VAH07") & (P.k == 10)].copy()
vg = v[v.model == "gru"].sort_values("mission_idx")
vx = v[v.model == "xgb_lka"].sort_values("mission_idx")
xt = vg["mission_idx"].to_numpy() + 10   # target mission (i+k)
fig2, ax = plt.subplots(figsize=(8.5, 5.0))
ax.plot(xt, vg["y_true"].to_numpy(), "-", color="black", lw=2.2, label="Actual landing $V_{min}$")
ax.plot(xt, vg["y_pred"].to_numpy(), "-", color=C["gru"], lw=1.8, alpha=0.9, label="GRU forecast")
ax.plot(vx["mission_idx"].to_numpy() + 10, vx["y_pred"].to_numpy(), "-", color=C["xgba"], lw=1.8, alpha=0.9, label="XGBoost forecast")
ax.axhline(THR, ls="--", color="crimson", lw=1.4, label=f"Violation threshold ({THR} V)")
ax.axhline(2.50, ls=":", color="gray", lw=1.0)
ax.set_xlabel("Mission index"); ax.set_ylabel("Landing $V_{min}$  (V)")
ax.set_title("VAH07 (4.0 V end-of-charge): k=10 landing-$V_{min}$ forecast\n"
             "GRU tracks the end-of-life collapse; XGBoost over-predicts")
mg = float(np.mean(np.abs(vg["y_pred"] - vg["y_true"])) * 1000)
mx = float(np.mean(np.abs(vx["y_pred"].to_numpy() - vx["y_true"].to_numpy())) * 1000)
ax.text(0.02, 0.04, f"MAE:  GRU {mg:.1f} mV   vs   XGBoost {mx:.1f} mV",
        transform=ax.transAxes, fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
ax.grid(alpha=0.25); ax.legend(fontsize=9, loc="upper right")
fig2.tight_layout(); fig2.savefig(FIG / "ch42_fig2_vah07_case.png", dpi=200, bbox_inches="tight")
plt.close(fig2)

print("\nSaved -> figures/ch42_results_table.csv, ch42_fig1_model_comparison.png, ch42_fig2_vah07_case.png")
print(f"VAH07 @k=10 trajectory MAE: GRU {mg:.1f} mV | XGBoost {mx:.1f} mV | n={len(vg)} missions")
