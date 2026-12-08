# 02_fleet_overview.py - Cross-cell EDA over all 22 cells (Bills et al. eVTOL dataset)
# Protocol groups transcribed from the dataset README.txt
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from config import DATA_DIR, WORK_DIR

DATA = DATA_DIR
OUT = WORK_DIR
CACHE = OUT / "cache"
FIG = OUT / "figures"
CACHE.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GROUP = {
    "VAH01": "baseline", "VAH17": "baseline", "VAH27": "baseline",
    "VAH02": "cruise 1000s", "VAH15": "cruise 1000s", "VAH22": "cruise 1000s",
    "VAH12": "cruise 400s", "VAH13": "cruise 600s", "VAH26": "cruise 600s",
    "VAH05": "power -10%", "VAH28": "power -10%", "VAH11": "power -20%",
    "VAH06": "charge C/2", "VAH24": "charge C/2",
    "VAH16": "charge 1.5C", "VAH20": "charge 1.5C",
    "VAH07": "CV 4.0V", "VAH23": "CV 4.1V",
    "VAH09": "ambient 20C", "VAH25": "ambient 20C",
    "VAH10": "ambient 30C", "VAH30": "ambient 35C",
}

rows, cap_traj, vmin_traj = [], {}, {}
files = sorted(DATA.glob("VAH??.csv"))  # exclude *_impedance.csv
print(f"found {len(files)} cell files", flush=True)

for fp in files:
    cell = fp.stem
    try:
        df = pd.read_csv(fp)
        c_res = int((df["cycleNumber"].diff() < 0).sum())
        t_res = int((df["time_s"].diff() < 0).sum())
        df["cyc_id"] = (df["cycleNumber"].diff() != 0).cumsum()
        g = df.groupby("cyc_id")
        per = pd.DataFrame({
            "q_dis": g["QDischarge_mA_h"].max(),
            "i_dis_max_A": -g["I_mA"].min() / 1000.0,
            "v_min": g["Ecell_V"].min(),
            "t_max": g["Temperature__C"].max(),
            "dur_s": g["time_s"].max() - g["time_s"].min(),
            "n_seg": g["Ns"].nunique(),
        })
        per.to_csv(CACHE / f"{cell}_per_cycle.csv")
        df.to_parquet(CACHE / f"{cell}.parquet")
        ns_set = ",".join(map(str, sorted(df["Ns"].unique())))
        # provisional classification: capacity tests = deep slow discharge; missions = high-power
        cap = per[(per["q_dis"] > 2000) & (per["i_dis_max_A"] < 5)]
        mis = per[per["i_dis_max_A"] >= 10]
        cap_traj[cell] = cap["q_dis"]
        vmin_traj[cell] = mis["v_min"].rolling(25, min_periods=5).median()
        soh_end = round(100 * cap["q_dis"].iloc[-1] / cap["q_dis"].iloc[0], 1) if len(cap) >= 2 else np.nan
        rows.append(dict(
            cell=cell, group=GROUP.get(cell, "?"), rows=len(df),
            days=round((df["time_s"].max() - df["time_s"].min()) / 86400, 1),
            cycles=int(per.shape[0]), resets=c_res, t_res=t_res, ns=ns_set,
            n_cap=len(cap),
            cap0=round(cap["q_dis"].iloc[0]) if len(cap) else np.nan,
            capN=round(cap["q_dis"].iloc[-1]) if len(cap) else np.nan,
            soh_end=soh_end, n_mis=len(mis),
            i_max=round(per["i_dis_max_A"].max(), 1),
            vmin_late=round(float(mis["v_min"].tail(20).median()), 3) if len(mis) else np.nan,
            tmax_late=round(float(mis["t_max"].tail(20).median()), 1) if len(mis) else np.nan,
            n_viol=int((mis["v_min"] <= 2.55).sum()),
        ))
        print(f"{cell}: ok  cycles={per.shape[0]} resets={c_res} ns=[{ns_set}] cap={len(cap)} mis={len(mis)}", flush=True)
        del df, per, g
        gc.collect()
    except Exception as e:
        print(f"{cell}: FAILED -> {e}", flush=True)

summ = pd.DataFrame(rows).set_index("cell")
summ.to_csv(OUT / "fleet_summary.csv")
print("\n=== FLEET SUMMARY ===", flush=True)
print(summ.to_string(), flush=True)

groups = sorted(set(GROUP.values()))
cmap = colormaps["tab20"]
gcol = {gname: cmap(i % 20) for i, gname in enumerate(groups)}
handles = [plt.Line2D([0], [0], color=gcol[gname], lw=2, label=gname) for gname in groups]

fig, ax = plt.subplots(figsize=(12, 6))
for cell, s in cap_traj.items():
    if len(s):
        ax.plot(s.index, s.values, "-o", ms=3, lw=1, color=gcol[GROUP[cell]], alpha=0.85)
        ax.annotate(cell.replace("VAH", ""), (s.index[-1], s.values[-1]), fontsize=6)
ax.legend(handles=handles, fontsize=8, ncol=2)
ax.set_xlabel("cycle (contiguous id)")
ax.set_ylabel("Capacity test QDischarge (mAh)")
ax.set_title("Fleet capacity fade - 22 cells, colored by protocol group")
fig.tight_layout()
fig.savefig(FIG / "fleet_capacity.png", dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
for cell, s in vmin_traj.items():
    if len(s):
        ax.plot(range(len(s)), s.values, lw=1, color=gcol[GROUP[cell]], alpha=0.8)
ax.axhline(2.5, color="k", ls="--", lw=1)
ax.text(5, 2.505, "2.5 V cutoff", fontsize=8)
ax.legend(handles=handles, fontsize=8, ncol=2)
ax.set_xlabel("mission index")
ax.set_ylabel("Mission V_min (rolling median, V)")
ax.set_title("Fleet mission minimum voltage over life")
fig.tight_layout()
fig.savefig(FIG / "fleet_vmin.png", dpi=140)
plt.close(fig)

print("\nFLEET DONE", flush=True)
