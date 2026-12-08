# 25_fig_lopo_and_conformal.py — figures: conformal calibration + LOPO-by-protocol
# Reads frozen CSVs, writes two 300-dpi PNGs into figures/ matching thesis house style.
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from config import DATA_DIR, WORK_DIR

sys.stdout.reconfigure(encoding="utf-8")
BASE = WORK_DIR
FIG = BASE / "figures"

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
rcParams["mathtext.fontset"] = "stix"
rcParams["axes.titlesize"] = 11
rcParams["axes.labelsize"] = 10
rcParams["xtick.labelsize"] = 9
rcParams["ytick.labelsize"] = 9
rcParams["legend.fontsize"] = 8.5
rcParams["axes.linewidth"] = 0.8

# ---------------------------------------------------------- Fig: conformal calibration
def fig_conformal():
    df = pd.read_csv(BASE / "conformal_summary.csv")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    # LEFT: PICP vs nominal, one line per horizon
    horizons = sorted(df["k"].unique())
    cmap = plt.cm.viridis(np.linspace(0.12, 0.85, len(horizons)))
    for c, k in zip(cmap, horizons):
        sub = df[df["k"] == k].sort_values("level_nominal")
        axL.plot(sub["level_nominal"], sub["PICP"], marker="o", ms=4.5,
                 lw=1.4, color=c, label=f"k = {k}")
    lims = [0.76, 0.97]
    axL.plot(lims, lims, ls="--", color="0.4", lw=1.0, label="ideal")
    axL.set_xlim(*lims); axL.set_ylim(*lims)
    axL.set_xlabel("Nominal coverage level")
    axL.set_ylabel("Empirical coverage (PICP)")
    axL.set_title("(a)  Marginal calibration", loc="left")
    axL.legend(frameon=False, ncol=2, handlelength=1.4, columnspacing=1.0)
    axL.grid(True, ls=":", lw=0.5, color="0.85")

    # RIGHT: mean interval width vs horizon, one line per nominal level
    levels = sorted(df["level_nominal"].unique())
    cmap2 = plt.cm.plasma(np.linspace(0.15, 0.75, len(levels)))
    for c, lv in zip(cmap2, levels):
        sub = df[df["level_nominal"] == lv].sort_values("k")
        axR.plot(sub["k"], sub["MPIW_mV"], marker="s", ms=4.5, lw=1.4,
                 color=c, label=f"{int(lv*100)} %")
    axR.set_xlabel("Forecast horizon  k  (missions)")
    axR.set_ylabel("Mean interval width (mV)")
    axR.set_title("(b)  Interval width grows with horizon", loc="left")
    axR.legend(frameon=False, title="Nominal", handlelength=1.4)
    axR.grid(True, ls=":", lw=0.5, color="0.85")

    fig.tight_layout()
    out = FIG / "ch46_conformal_calibration.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out.name)

# ---------------------------------------------------------- Fig: LOPO by protocol (k=25)
def fig_lopo():
    df = pd.read_csv(BASE / "lopo_by_protocol.csv")
    d = df[df["k"] == 25].copy()
    order = ["baseline", "charge_current", "temperature", "cruise_time",
             "eoc_voltage", "power_reduction"]
    d["group"] = pd.Categorical(d["group"], categories=order, ordered=True)
    d = d.sort_values("group")
    labels = ["Baseline", "Charge\ncurrent", "Temperature", "Cruise\ntime",
              "EOC\nvoltage", "Power\nreduction"]
    x = np.arange(len(d)); w = 0.38

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    b1 = ax.bar(x - w/2, d["gbm_LOCO_MAE_mV"], w, label="LOCO (seen protocol)",
                color="#3b6ea5", edgecolor="black", lw=0.5)
    b2 = ax.bar(x + w/2, d["gbm_LOPO_MAE_mV"], w, label="LOPO (unseen protocol)",
                color="#c44e52", edgecolor="black", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean absolute error (mV),  k = 25")
    ax.set_title("Generalisation to an unseen operating protocol", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, axis="y", ls=":", lw=0.5, color="0.85")

    # annotate the power_reduction LOPO bar (off the top) with its true value
    pr = d[d["group"] == "power_reduction"]
    if len(pr):
        val = float(pr["gbm_LOPO_MAE_mV"].iloc[0])
        ax.annotate(f"{val:.0f} mV", xy=(x[-1] + w/2, ax.get_ylim()[1]),
                    xytext=(x[-1] + w/2, ax.get_ylim()[1] * 0.86),
                    ha="center", va="top", fontsize=8.5, color="#c44e52",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color="#c44e52", lw=1.0))
    fig.tight_layout()
    out = FIG / "ch45_lopo_by_protocol.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out.name)

if __name__ == "__main__":
    fig_conformal()
    fig_lopo()
    print("done")
