# 04_segment_events.py - physics-based event segmentation (ignores cycleNumber & Ns)
# Mission = two high-power discharge runs (takeoff+landing) bridged by cruise.
# Capacity test = merged slow C/5 deep-discharge block; capacity from trapezoidal integration.
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
CACHE, CLEAN, FIG = BASE / "cache", BASE / "clean", BASE / "figures"
CLEAN.mkdir(exist_ok=True)

HI_A = 8.0          # A; only takeoff/landing exceed this
MISS_GAP = 1500.0   # s; max takeoff->landing separation (cruise <= 1000s)
CAP_GAP = 600.0     # s; merge slow runs across C/50 resistance interludes
CAP_MIN_DUR = 3600.0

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

def runs(mask):
    m = mask.astype(np.int8)
    d = np.diff(m)
    s = np.where(d == 1)[0] + 1
    e = np.where(d == -1)[0] + 1
    if m[0]:
        s = np.r_[0, s]
    if m[-1]:
        e = np.r_[e, m.size]
    return list(zip(s.tolist(), e.tolist()))

def merge(rs, t, gap):
    out = []
    for r in rs:
        if out and t[r[0]] - t[out[-1][-1][1] - 1] < gap:
            out[-1].append(r)
        else:
            out.append([r])
    return out

rows_sum, cap_traj, vmin_traj = [], {}, {}

for fp in sorted(CACHE.glob("VAH*.parquet")):
    cell = fp.stem
    df = pd.read_parquet(fp)
    df = df[~df["time_s"].duplicated(keep="first")].reset_index(drop=True)
    df["Ecell_V"] = df["Ecell_V"].where(df["Ecell_V"] <= 4.4).interpolate(limit_direction="both")
    t = df["time_s"].to_numpy(float)
    I = df["I_mA"].to_numpy(float) / 1000.0
    V = df["Ecell_V"].to_numpy(float)
    T = df["Temperature__C"].to_numpy(float)
    dis = np.maximum(0.0, -I)

    ev = []
    for g in merge(runs(I < -HI_A), t, MISS_GAP):
        i0, i1 = g[0][0], g[-1][1]
        to0, to1 = g[0]
        row = dict(type="mission", t_start=t[i0], t_end=t[i1 - 1],
                   dur_s=t[i1 - 1] - t[i0], n_hi=len(g),
                   gap_flag=bool(np.diff(t[i0:i1]).max() > 600) if i1 - i0 > 1 else False,
                   q_mAh=float(np.trapezoid(dis[i0:i1], t[i0:i1]) / 3.6),
                   e_Wh=float(np.trapezoid(dis[i0:i1] * V[i0:i1], t[i0:i1]) / 3600.0),
                   to_dur=t[to1 - 1] - t[to0], to_ipk=float(-I[to0:to1].min()),
                   to_vmin=float(V[to0:to1].min()), to_tmax=float(T[to0:to1].max()))
        if len(g) >= 2:
            l0, l1 = g[-1]
            row.update(land_dur=t[l1 - 1] - t[l0], land_ipk=float(-I[l0:l1].min()),
                       land_vmin=float(V[l0:l1].min()), land_tmax=float(T[l0:l1].max()),
                       cr_dur=t[l0] - t[to1 - 1],
                       cr_imean=float(-I[to1:l0].mean()) if l0 > to1 else np.nan)
        ev.append(row)

    slow = (I < -0.2) & (I > -2.0)
    for g in merge(runs(slow), t, CAP_GAP):
        i0, i1 = g[0][0], g[-1][1]
        if t[i1 - 1] - t[i0] < CAP_MIN_DUR or V[i0:i1].min() > 2.7:
            continue
        ev.append(dict(type="captest", t_start=t[i0], t_end=t[i1 - 1],
                       dur_s=t[i1 - 1] - t[i0], n_hi=0, gap_flag=False,
                       q_mAh=float(np.trapezoid(dis[i0:i1], t[i0:i1]) / 3.6),
                       e_Wh=float(np.trapezoid(dis[i0:i1] * V[i0:i1], t[i0:i1]) / 3600.0)))

    E = pd.DataFrame(ev).sort_values("t_start").reset_index(drop=True)
    E.index.name = "event_idx"
    E.to_csv(CLEAN / f"{cell}_events.csv")
    mis = E[E["type"] == "mission"]
    cap = E[E["type"] == "captest"]
    cap_traj[cell] = cap["q_mAh"].reset_index(drop=True)
    if "land_vmin" in mis.columns and len(mis):
        vmin_traj[cell] = mis["land_vmin"].rolling(25, min_periods=5).median().reset_index(drop=True)
    else:
        vmin_traj[cell] = pd.Series(dtype=float)
    soh = round(100 * cap["q_mAh"].iloc[-1] / cap["q_mAh"].iloc[0], 1) if len(cap) >= 2 else np.nan
    n_flag = int(mis["gap_flag"].sum() + (mis["n_hi"] != 2).sum()) if len(mis) else 0
    rows_sum.append(dict(
        cell=cell, group=GROUP.get(cell, "?"),
        n_mis=len(mis), n_cap=len(cap), total=len(E), n_flag=n_flag,
        to_dur=round(float(mis["to_dur"].median()), 1) if len(mis) else np.nan,
        land_dur=round(float(mis["land_dur"].median()), 1) if "land_dur" in mis.columns and len(mis) else np.nan,
        cap0=round(float(cap["q_mAh"].iloc[0])) if len(cap) else np.nan,
        capN=round(float(cap["q_mAh"].iloc[-1])) if len(cap) else np.nan,
        soh_end=soh,
        viol=int((mis["land_vmin"] <= 2.55).sum()) if "land_vmin" in mis.columns else 0))
    print(f"{cell}: missions={len(mis)} caps={len(cap)} total={len(E)} flags={n_flag}", flush=True)
    del df
    gc.collect()

S = pd.DataFrame(rows_sum).set_index("cell")
S.to_csv(BASE / "fleet_summary_clean.csv")
print("\n=== CLEAN FLEET SUMMARY ===", flush=True)
print(S.to_string(), flush=True)
print("\n=== VALIDATION vs published paper ===", flush=True)
for c, exp in {"VAH07": 275, "VAH12": 2348, "VAH01": 845}.items():
    got = int(S.loc[c, "total"])
    print(f"{c}: expected~{exp}  got={got}  diff={got - exp}", flush=True)

groups = sorted(set(GROUP.values()))
cmap = colormaps["tab20"]
gcol = {gname: cmap(i % 20) for i, gname in enumerate(groups)}
handles = [plt.Line2D([0], [0], color=gcol[g], lw=2, label=g) for g in groups]

fig, ax = plt.subplots(figsize=(12, 6))
for cell, s in cap_traj.items():
    if len(s):
        ax.plot(s.index, s.values, "-o", ms=3, lw=1, color=gcol[GROUP[cell]], alpha=0.85)
        ax.annotate(cell.replace("VAH", ""), (s.index[-1], s.values[-1]), fontsize=6)
ax.legend(handles=handles, fontsize=8, ncol=2)
ax.set_xlabel("RPT index")
ax.set_ylabel("Capacity (mAh, integrated)")
ax.set_title("Fleet capacity fade - physics-based recut (22 cells)")
fig.tight_layout()
fig.savefig(FIG / "fleet_capacity_clean.png", dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
for cell, s in vmin_traj.items():
    if len(s):
        ax.plot(range(len(s)), s.values, lw=1, color=gcol[GROUP[cell]], alpha=0.8)
ax.axhline(2.5, color="k", ls="--", lw=1)
ax.text(5, 2.505, "2.5 V cutoff", fontsize=8)
ax.legend(handles=handles, fontsize=8, ncol=2)
ax.set_xlabel("mission index")
ax.set_ylabel("Landing V_min (rolling median, V)")
ax.set_title("Fleet landing minimum voltage over life - clean recut")
fig.tight_layout()
fig.savefig(FIG / "fleet_vmin_clean.png", dpi=140)
plt.close(fig)

print("\nRECUT DONE", flush=True)
