"""Fig. 1 of the maintenance-policy paper: operating curve of the multi-horizon alarm.

Reads results/decision_sweep.csv (written by decision_layer/20_decision_framework.py) and draws
(a) useful detection against false-alarm cells, parametric in the alarm threshold, and
(b) useful detection against the alarm threshold, for the GRU and XGBoost forecasts.
Writes results/paperB_fig1_operating_curve.png (300 dpi) and .pdf next to this script.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "results" / "decision_sweep.csv"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

R = pd.read_csv(SRC)
N_FAIL, N_HEALTHY, L_MIN = 16, 6, 10
COL = {"gru": "#1a73e8", "xgb_lka": "#e8710a"}
NAME = {"gru": "GRU", "xgb_lka": "XGBoost"}
# marker and line style differ by model as well as colour, so the curves stay distinct in greyscale
MK = {"gru": "o", "xgb_lka": "s"}
LS = {"gru": "-", "xgb_lka": "--"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "font.family": "DejaVu Sans"})
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.3))

for m in ("gru", "xgb_lka"):
    sub = R[R.model == m].sort_values(["false_cells", "detect_rate"])
    axA.plot(sub.false_cells, sub.detect_rate * 100, LS[m], color=COL[m], alpha=0.55, lw=1.2)
    axA.scatter(sub.false_cells, sub.detect_rate * 100, color=COL[m], marker=MK[m], s=12, alpha=0.7, label=NAME[m])
    offs = {"gru": {2.55: (6, 3), 2.60: (6, 3), 2.62: (6, 3)},
            "xgb_lka": {2.55: (6, -9), 2.60: (6, -9), 2.62: (6, -9)}}[m]
    for thr, (dx, dy) in offs.items():
        r = R[(R.model == m) & (R.threshold.round(3) == thr)].iloc[0]
        axA.scatter(r.false_cells, r.detect_rate * 100, color=COL[m], marker=MK[m], s=40, ec="black", lw=0.6, zorder=5)
        axA.annotate(f"{thr:.2f} V", (r.false_cells, r.detect_rate * 100), textcoords="offset points",
                     xytext=(dx, dy), fontsize=7.5, color=COL[m])
axA.set_xlabel(f"False-alarm cells (of {N_HEALTHY} that never fail)")
axA.set_ylabel(f"Useful detection (%), lead ≥ {L_MIN} missions")
axA.set_title("(a) Operating curve", loc="left")
axA.set_xlim(-0.3, max(R.false_cells) + 0.6); axA.set_ylim(0, 105)
axA.set_xticks(range(int(max(R.false_cells)) + 1))
axA.grid(alpha=0.25); axA.legend(loc="lower right", frameon=False)

for m in ("gru", "xgb_lka"):
    sub = R[R.model == m].sort_values("threshold")
    axB.plot(sub.threshold, sub.detect_rate * 100, LS[m], marker=MK[m], color=COL[m], ms=3, lw=1.1, label=NAME[m])
    fa = sub[sub.false_cells > 0].threshold.min()
    axB.axvline(fa, color=COL[m], ls=":", lw=0.9)
r = R[(R.model == "gru") & (R.threshold.round(3) == 2.60)].iloc[0]
axB.scatter(2.60, r.detect_rate * 100, marker="*", s=110, color=COL["gru"], ec="black", lw=0.6, zorder=6)
axB.annotate(f"GRU at 2.60 V:\n{int(r.useful)}/{N_FAIL} detected, 0 false alarms", (2.60, r.detect_rate * 100),
             xycoords="data", xytext=(2.502, 78), textcoords="data", fontsize=7.5, color=COL["gru"],
             arrowprops=dict(arrowstyle="->", color=COL["gru"], lw=0.7))
axB.set_xlabel("Alarm threshold (V)")
axB.set_ylabel(f"Useful detection (%), lead ≥ {L_MIN} missions")
axB.set_title("(b) Detection against alarm threshold", loc="left")
axB.set_ylim(0, 105); axB.grid(alpha=0.25); axB.legend(loc="lower right", frameon=False)
axB.text(0.02, 0.97, "dotted: first threshold with a false alarm", transform=axB.transAxes,
         fontsize=7.5, va="top", color="#555555")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"paperB_fig1_operating_curve.{ext}", dpi=300, bbox_inches="tight")
print("saved", OUT / "paperB_fig1_operating_curve.png")
