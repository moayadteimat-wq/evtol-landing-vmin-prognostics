# figS1_conformal_calibration.py - Paper A Fig. S1 from results/conformal_summary.csv (300 dpi PNG + PDF).
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
C = pd.read_csv(ROOT / "results" / "conformal_summary.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
cols = {1: "#9ecae1", 10: "#6baed6", 25: "#3182bd", 50: "#08519c", 100: "#08306b"}
for k, g in C.groupby("k"):
    a.plot(g.level_nominal, g.PICP, "o-", ms=4, lw=1, color=cols[k], label=f"k = {k}")
    b.plot(g.level_nominal, g.MPIW_mV, "o-", ms=4, lw=1, color=cols[k])
a.plot([0.78, 0.97], [0.78, 0.97], "--", color="0.5", lw=0.8, label="perfect calibration")
a.set_xlabel("Nominal coverage 1 − α"); a.set_ylabel("Empirical coverage (PICP)"); a.set_xticks([0.8, 0.9, 0.95]); a.set_ylim(0.75, 0.98)
a.legend(frameon=False, loc="upper left"); a.grid(alpha=0.25, lw=0.5); a.text(0.02, 0.02, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold")
b.set_xlabel("Nominal coverage 1 − α"); b.set_ylabel("Mean interval width (mV)"); b.set_xticks([0.8, 0.9, 0.95]); b.grid(alpha=0.25, lw=0.5); b.text(0.02, 0.92, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(w_pad=2)
out = ROOT / "figures" / "paperA_figS1_conformal_calibration"
fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight"); fig.savefig(str(out) + ".pdf", bbox_inches="tight")
print("saved", out)
