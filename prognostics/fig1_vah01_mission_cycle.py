# fig1_vah01_mission_cycle.py - Paper A Fig. 1: one representative VAH01 mission cycle at 300 dpi.
# Reads VAH01.parquet from WORK_DIR (cached by 01_explore_vah01.py). Writes into <repo>/figures/.
# Same cycle-selection rule as 01_explore_vah01.py (third cycle with the modal segment count),
# but phases are labelled from the current waveform instead of the tester's Ns index, no title,
# journal sizing, PNG 300 dpi + vector PDF (TrueType embedded).
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK_DIR

BASE = WORK_DIR
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
OUTNAME = "paperA_fig1_vah01_mission_cycle"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})

df = pd.read_parquet(BASE / "VAH01.parquet")
if "cyc_id" not in df:
    df["cyc_id"] = (df["cycleNumber"].diff() != 0).cumsum()
g = df.groupby("cyc_id")
n_seg = g["Ns"].nunique()
mode_nseg = n_seg.mode()[0]
mission = n_seg.index[n_seg == mode_nseg]
c = mission[2] if len(mission) > 2 else mission[0]
one = df[df["cyc_id"] == c].copy()
one["t_min"] = (one["time_s"] - one["time_s"].min()) / 60.0
I = one["I_mA"].to_numpy() / 1000.0
t = one["t_min"].to_numpy()
print(f"cycle {c} raw_cycle {one['cycleNumber'].iloc[0]} rows {len(one)} dur {t[-1]:.1f} min  Vmin {one['Ecell_V'].min():.3f}")

# ---- phase labelling from the current waveform ----
cls = np.full(len(I), "rest", dtype=object)
cls[I < -8.0] = "high"
cls[(I <= -1.0) & (I >= -8.0)] = "cruise"
cls[I > 0.3] = "charge"
runs = []
start = 0
for i in range(1, len(cls) + 1):
    if i == len(cls) or cls[i] != cls[start]:
        runs.append([cls[start], start, i - 1]); start = i
tsec = one["time_s"].to_numpy()
merged = []
for lab, a, b in runs:
    if merged and (tsec[b] - tsec[a]) < 20:
        merged[-1][2] = b
    else:
        merged.append([lab, a, b])
runs2 = []
for lab, a, b in merged:
    if runs2 and runs2[-1][0] == lab:
        runs2[-1][2] = b
    else:
        runs2.append([lab, a, b])
names, n_hi, n_rest = [], 0, 0
for lab, a, b in runs2:
    if lab == "high":
        n_hi += 1; names.append("Take-off" if n_hi == 1 else "Landing")
    elif lab == "cruise":
        names.append("Cruise")
    elif lab == "charge":
        names.append("CC–CV charge")
    else:
        n_rest += 1; names.append("Rest")
for (lab, a, b), nm in zip(runs2, names):
    print(f"  {nm:13s} {t[a]:7.2f}-{t[b]:7.2f} min  I[{I[a:b+1].min():6.2f},{I[a:b+1].max():6.2f}] A")

colors = {"Take-off": "#fde0dd", "Landing": "#fde0dd", "Cruise": "#e0ecf4", "CC–CV charge": "#e5f5e0", "Rest": "#f7f7f7"}
fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.8), sharex=True)
for ax in axes:
    for (lab, a, b), nm in zip(runs2, names):
        ax.axvspan(t[a], t[b], color=colors[nm], lw=0, zorder=0)
axes[0].plot(t, one["Ecell_V"], color="#1f2d3d", lw=0.9)
axes[1].plot(t, I, color="#b2182b", lw=0.9)
axes[2].plot(t, one["Temperature__C"], color="#2166ac", lw=0.9)
axes[0].set_ylabel("Terminal voltage (V)")
axes[1].set_ylabel("Current (A)")
axes[2].set_ylabel("Surface temperature (°C)")
axes[2].set_xlabel("Time within cycle (min)")
axes[1].axhline(0, color="0.6", lw=0.6, ls=":")
for ax in axes:
    ax.grid(alpha=0.2, lw=0.5); ax.set_xlim(t[0], t[-1])

# phase labels: wide phases labelled inside the top panel; short ones (take-off, landing)
# labelled above the top panel with a short leader line so nothing overlaps
ymin, ymax = axes[0].get_ylim()
ytxt = ymax - 0.05 * (ymax - ymin)
for (lab, a, b), nm in zip(runs2, names):
    width = t[b] - t[a]
    mid = (t[a] + t[b]) / 2
    if nm == "Rest" and width < 3:
        continue
    if width >= 6:
        axes[0].text(mid, ytxt, nm, ha="center", va="top", fontsize=7.5, color="0.25")
    else:
        dx = -5.5 if nm == "Take-off" else 4.5
        axes[0].annotate(nm, xy=(mid, ymax), xytext=(mid + dx, ymax + 0.09 * (ymax - ymin)),
                         xycoords="data", textcoords="data", ha="center", va="bottom", fontsize=7.5, color="0.25",
                         annotation_clip=False, arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6, shrinkA=0, shrinkB=0))
axes[0].set_ylim(ymin, ymax)

# mark the landing minimum
land_idx = [i for (lab, a, b), nm in zip(runs2, names) if nm == "Landing" for i in range(a, b + 1)]
if land_idx:
    j = land_idx[int(np.argmin(one["Ecell_V"].to_numpy()[land_idx]))]
    vmin = one["Ecell_V"].iloc[j]
    axes[0].plot(t[j], vmin, "o", ms=4, color="#b2182b", zorder=5)
    axes[0].annotate(f"landing V$_{{\\min}}$ = {vmin:.3f} V", xy=(t[j], vmin), xytext=(t[j] - 24, vmin - 0.03),
                     fontsize=7.5, color="#b2182b", ha="right", va="center",
                     arrowprops=dict(arrowstyle="-", color="#b2182b", lw=0.6))
fig.tight_layout(h_pad=0.6)
fig.subplots_adjust(top=0.93)
fig.savefig(FIG / f"{OUTNAME}.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / f"{OUTNAME}.pdf", bbox_inches="tight")
plt.close(fig)
print("saved", FIG / f"{OUTNAME}.png")
