# 19_functional_rul.py - functional RUL + alarm lead-time (RQ3).
# Functional EOL = first clean mission with land_vmin <= threshold.
# Alarm (look-ahead k): at anchor mission i the model forecasts V_min(i+k); if <= threshold -> alarm.
#   lead-time = true_onset - first_alarm_mission  (missions of ADVANCE warning; >0 good)
#   hit = alarm fired at/before onset; late = fired after onset; miss = violating cell, no alarm;
#   false_alarm = non-violating cell with an alarm.
# Uses validated per-mission preds (seqmodel_preds.parquet: gru, xgb_lka) + modeling_dataset_plus.
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = WORK_DIR
FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
THRS = [2.50, 2.55, 2.60]
KS = [10, 25, 50]
MODELS = ["gru", "xgb_lka"]
PRIM_K, PRIM_THR = 25, 2.55

# ---- true functional onset per cell (clean missions) ----
D = pd.read_parquet(BASE / "modeling_dataset_plus.parquet")
D = D[D["clean"] & D["land_vmin"].notna()].sort_values(["cell", "mission_idx"])
cells = sorted(D["cell"].unique().tolist())
onset = {thr: {} for thr in THRS}        # onset[thr][cell] = first mission_idx with vmin<=thr (or None)
last_m = {}
for c in cells:
    s = D[D["cell"] == c]
    last_m[c] = int(s["mission_idx"].max())
    for thr in THRS:
        viol = s[s["land_vmin"] <= thr]
        onset[thr][c] = int(viol["mission_idx"].min()) if len(viol) else None

# ---- predictions ----
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")

def first_alarm(model, k, thr, c):
    sub = P[(P.model == model) & (P.k == k) & (P.cell == c)]
    al = sub[sub["y_pred"] <= thr]
    return int(al["mission_idx"].min()) if len(al) else None

# ---- evaluate all combos ----
summ, percell = [], []
for thr in THRS:
    for k in KS:
        for model in MODELS:
            leads, hits, lates, misses, falses, n_viol = [], 0, 0, 0, 0, 0
            for c in cells:
                on = onset[thr][c]
                fa = first_alarm(model, k, thr, c)
                if on is not None:
                    n_viol += 1
                    if fa is None:
                        misses += 1; status = "MISS"; lead = None
                    else:
                        lead = on - fa
                        if lead >= 0:
                            hits += 1; status = "HIT"; leads.append(lead)
                        else:
                            lates += 1; status = "LATE"
                else:
                    status = "no-viol"; lead = None
                    if fa is not None:
                        falses += 1
                if thr == PRIM_THR and k == PRIM_K:
                    percell.append(dict(cell=c, n_missions=last_m[c] + 1, true_onset=on,
                                        model=model, first_alarm=fa, lead_time=lead, status=status))
            summ.append(dict(threshold=thr, k=k, model=model, n_violating=n_viol,
                             hits=hits, late=lates, miss=misses, false_alarm=falses,
                             hit_rate=round(hits / n_viol, 3) if n_viol else np.nan,
                             median_lead=int(np.median(leads)) if leads else None,
                             mean_lead=round(float(np.mean(leads)), 1) if leads else None))

S = pd.DataFrame(summ); S.to_csv(BASE / "rul_alarm_summary.csv", index=False)
PC = pd.DataFrame(percell); PC.to_csv(BASE / "rul_percell_k25_thr255.csv", index=False)

print("=== how many cells actually violate each threshold (of 22) ===")
for thr in THRS:
    print(f"  thr={thr}: {sum(v is not None for v in onset[thr].values())} violating")
print("\n=== ALARM SUMMARY (look-ahead k, threshold) ===")
print(S.to_string(index=False))

print(f"\n=== PER-CELL @ k={PRIM_K}, thr={PRIM_THR}  (violating cells) ===")
piv = PC.pivot_table(index="cell", columns="model", values=["first_alarm", "lead_time", "status"], aggfunc="first")
g = PC[PC.model == "gru"].set_index("cell"); x = PC[PC.model == "xgb_lka"].set_index("cell")
print(f"{'cell':8s}{'onset':>7s}{'GRU_alarm':>10s}{'GRU_lead':>9s}{'GRU':>6s}{'XGB_alarm':>10s}{'XGB_lead':>9s}{'XGB':>6s}")
for c in cells:
    if g.loc[c, "true_onset"] is None:
        continue
    def fmt(v): return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else str(int(v))
    print(f"{c:8s}{fmt(g.loc[c,'true_onset']):>7s}{fmt(g.loc[c,'first_alarm']):>10s}{fmt(g.loc[c,'lead_time']):>9s}"
          f"{g.loc[c,'status']:>6s}{fmt(x.loc[c,'first_alarm']):>10s}{fmt(x.loc[c,'lead_time']):>9s}{x.loc[c,'status']:>6s}")

# ---- FIGURE: advance-warning lead-time per violating cell, GRU vs XGB (primary setting) ----
from matplotlib.lines import Line2D
from config import DATA_DIR, WORK_DIR
viol_cells = [c for c in cells if onset[PRIM_THR][c] is not None]
viol_cells = sorted(viol_cells, key=lambda c: (g.loc[c, "lead_time"] if g.loc[c, "lead_time"] is not None else -1e9), reverse=True)
fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(viol_cells) + 1.5))
for i, c in enumerate(viol_cells):
    gv, xv = g.loc[c, "lead_time"], x.loc[c, "lead_time"]
    gmiss = g.loc[c, "status"] == "MISS"; xmiss = x.loc[c, "status"] == "MISS"
    gx = 0 if gmiss else gv; xx = 0 if xmiss else xv
    ax.plot([min(gx, xx), max(gx, xx)], [i, i], color="#e3e3e3", lw=6, zorder=1, solid_capstyle="round")
    if gmiss:
        ax.scatter(0, i + 0.16, marker="X", color="crimson", edgecolor="#1a73e8", s=130, lw=1.4, zorder=4)
    else:
        ax.scatter(gv, i + 0.16, color="#1a73e8", s=95, zorder=4)
    if xmiss:
        ax.scatter(0, i - 0.16, marker="X", color="crimson", edgecolor="#e8710a", s=130, lw=1.4, zorder=4)
    else:
        ax.scatter(xv, i - 0.16, color="#e8710a", marker="s", s=80, zorder=4)
ax.axvline(0, color="crimson", ls="--", lw=1.3)
ax.set_yticks(np.arange(len(viol_cells))); ax.set_yticklabels(viol_cells, fontsize=8.5)
for c in ["VAH07", "VAH11"]:
    if c in viol_cells:
        ax.get_yticklabels()[viol_cells.index(c)].set_color("crimson"); ax.get_yticklabels()[viol_cells.index(c)].set_fontweight("bold")
ax.set_xlabel(f"Alarm advance warning (missions before violation)   @ k={PRIM_K}, threshold={PRIM_THR} V")
ax.set_title("Functional-failure early warning per cell  (GRU vs XGBoost)\n"
             "right of line = earlier warning  |  left = late  |  X = missed (no warning)")
ax.set_ylim(-0.6, len(viol_cells) - 0.4); ax.grid(alpha=0.2, axis="x")
leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#1a73e8", markersize=10, label="GRU"),
       Line2D([0], [0], marker="s", color="w", markerfacecolor="#e8710a", markersize=10, label="XGBoost"),
       Line2D([0], [0], marker="X", color="w", markerfacecolor="crimson", markersize=11, label="missed (no warning)")]
ax.legend(handles=leg, fontsize=9, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "ch43_alarm_leadtime.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("\nSaved -> rul_alarm_summary.csv, rul_percell_k25_thr255.csv, figures/ch43_alarm_leadtime.png")
