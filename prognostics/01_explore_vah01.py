# 01_explore_vah01.py - First look at Bills et al. eVTOL dataset, cell VAH01 (baseline)
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATA_DIR, WORK_DIR

DATA = DATA_DIR
OUT = WORK_DIR
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

print("Loading VAH01.csv ...")
df = pd.read_csv(DATA / "VAH01.csv")
print(f"rows={len(df):,}  cols={df.shape[1]}")
print(f"duration={(df['time_s'].max()-df['time_s'].min())/86400:.1f} days")
print("Ns values:", sorted(df['Ns'].unique()))

# data sanity: do time / cycleNumber ever reset? (README warns cycle numbers are raw)
t_resets = int((df['time_s'].diff() < 0).sum())
c_resets = int((df['cycleNumber'].diff() < 0).sum())
print(f"time resets={t_resets}  cycleNumber resets={c_resets}")

# robust cycle id: new id whenever cycleNumber changes (handles resets)
df['cyc_id'] = (df['cycleNumber'].diff() != 0).cumsum()
print(f"raw unique cycleNumber={df['cycleNumber'].nunique()}  contiguous cycles={df['cyc_id'].nunique()}")

# cache as parquet for fast reload in later scripts
df.to_parquet(OUT / "VAH01.parquet")

# ---- per-cycle aggregates ----
g = df.groupby("cyc_id")
agg = pd.DataFrame({
    "raw_cycle": g["cycleNumber"].first(),
    "q_dis_mAh": g["QDischarge_mA_h"].max(),
    "q_chg_mAh": g["QCharge_mA_h"].max(),
    "e_dis_Wh": g["EnergyDischarge_W_h"].max(),
    "t_max_C": g["Temperature__C"].max(),
    "v_min": g["Ecell_V"].min(),
    "dur_s": g["time_s"].max() - g["time_s"].min(),
    "n_seg": g["Ns"].nunique(),
    "n_rows": g.size(),
})
agg.to_csv(OUT / "vah01_per_cycle.csv")
print("\nper-cycle aggregates (first 8):")
print(agg.head(8).round(1).to_string())
print("\nper-cycle aggregates (last 5):")
print(agg.tail(5).round(1).to_string())
print("\nn_seg distribution:")
print(agg["n_seg"].value_counts().sort_index().to_string())

# ---- figure 1: one early mission cycle, segments colored by Ns ----
mode_nseg = agg["n_seg"].mode()[0]
mission = agg.index[agg["n_seg"] == mode_nseg]
c = mission[2] if len(mission) > 2 else mission[0]
one = df[df["cyc_id"] == c].copy()
one["t_min"] = (one["time_s"] - one["time_s"].min()) / 60
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ns, sub in one.groupby("Ns"):
    axes[0].plot(sub["t_min"], sub["Ecell_V"], ".", ms=2, label=f"Ns={ns}")
    axes[1].plot(sub["t_min"], sub["I_mA"] / 1000, ".", ms=2)
    axes[2].plot(sub["t_min"], sub["Temperature__C"], ".", ms=2)
axes[0].set_ylabel("Voltage (V)")
axes[1].set_ylabel("Current (A)")
axes[2].set_ylabel("Temp (C)")
axes[2].set_xlabel("Time in cycle (min)")
axes[0].legend(ncol=8, fontsize=7, markerscale=4)
axes[0].set_title(f"VAH01 - cycle {c} (raw_cycle {agg.loc[c,'raw_cycle']}) - segments by Ns")
fig.tight_layout()
fig.savefig(FIG / "vah01_mission_cycle.png", dpi=140)
plt.close(fig)

# ---- figure 2: discharge throughput over life ----
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(agg.index, agg["q_dis_mAh"], ".", ms=3)
ax.set_xlabel("cycle (contiguous id)")
ax.set_ylabel("Max QDischarge per cycle (mAh)")
ax.set_title("VAH01 - discharge throughput per cycle over life")
fig.tight_layout()
fig.savefig(FIG / "vah01_fade.png", dpi=140)
plt.close(fig)
print("\nSaved figures to", FIG)
