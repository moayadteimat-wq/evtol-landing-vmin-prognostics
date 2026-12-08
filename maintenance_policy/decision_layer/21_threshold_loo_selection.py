# 21_threshold_loo_selection.py - R-A: leave-one-cell-out alarm-threshold selection (guards L1).
# For each held-out cell: choose the combined-horizon GRU alarm threshold on the OTHER 21 cells
# (max useful detection subject to zero false alarms; ties -> highest threshold), then apply it
# to the held-out cell. Aggregating over the 22 folds gives an honest, out-of-sample estimate of
# the recommended-policy performance. Functional EOL fixed at 2.55 V (thesis definition).
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from pathlib import Path
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
KS = [10, 25, 50]
EOL_THR = 2.55
MIN_LEAD = 10
GRID = np.round(np.arange(2.50, 2.7001, 0.005), 3)

# ---- truth: functional onsets on clean missions ----
D = pd.read_parquet(BASE / "modeling_dataset_plus.parquet")
D = D[D["clean"] & D["land_vmin"].notna()].sort_values(["cell", "mission_idx"])
cells = sorted(D["cell"].unique().tolist())
onset = {}
for c in cells:
    v = D[(D.cell == c) & (D.land_vmin <= EOL_THR)]
    onset[c] = int(v.mission_idx.min()) if len(v) else None
failing = [c for c in cells if onset[c] is not None]
healthy = [c for c in cells if onset[c] is None]

# ---- GRU combined-horizon predictions, min over k per anchor mission ----
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
P = P[(P.model == "gru") & (P.k.isin(KS))]
piv = P.pivot_table(index=["cell", "mission_idx"], columns="k", values="y_pred")
minpred = piv.min(axis=1)  # alarm fires when min over horizons <= threshold

first_alarm = {}  # first_alarm[cell] = sorted series mission_idx -> minpred
for c in cells:
    s = minpred.loc[c].sort_index() if c in minpred.index.get_level_values(0) else pd.Series(dtype=float)
    first_alarm[c] = s

def alarm_mission(c, thr):
    s = first_alarm[c]
    fired = s.index[(s.values <= thr)]
    return int(fired.min()) if len(fired) else None

def eval_cells(cell_list, thr):
    useful = false = 0
    for c in cell_list:
        a = alarm_mission(c, thr)
        if onset[c] is None:
            false += int(a is not None)
        else:
            useful += int(a is not None and (onset[c] - a) >= MIN_LEAD)
    return useful, false

# ---- LOO threshold selection ----
rows = []
for held in cells:
    train = [c for c in cells if c != held]
    best = None  # (useful, thr)
    for thr in GRID:
        u, f = eval_cells(train, thr)
        if f == 0 and (best is None or u > best[0] or (u == best[0] and thr > best[1])):
            best = (u, thr)
    if best is None:  # no zero-FA threshold on training cells (should not happen)
        cand = [(eval_cells(train, t), t) for t in GRID]
        cand.sort(key=lambda z: (z[0][1], -z[0][0], -z[1]))
        best = (cand[0][0][0], cand[0][1])
    thr_star = best[1]
    a = alarm_mission(held, thr_star)
    if onset[held] is None:
        outcome = "FALSE_ALARM" if a is not None else "OK_quiet"
        lead = np.nan
    else:
        lead = (onset[held] - a) if a is not None else np.nan
        outcome = ("USEFUL" if (a is not None and lead >= MIN_LEAD)
                   else ("LATE" if a is not None else "MISS"))
    rows.append(dict(cell=held, kind=("failing" if onset[held] is not None else "healthy"),
                     chosen_thr=thr_star, train_useful=best[0], onset=onset[held],
                     first_alarm=a, lead=lead, outcome=outcome))

R = pd.DataFrame(rows)
R.to_csv(BASE / "ra_loo_threshold.csv", index=False)

# ---- summary ----
fa = int((R.outcome == "FALSE_ALARM").sum())
useful = int((R.outcome == "USEFUL").sum())
late = int((R.outcome == "LATE").sum())
miss = int((R.outcome == "MISS").sum())
med_lead = float(R.loc[R.outcome == "USEFUL", "lead"].median())
print(R.to_string(index=False))
print("\n== R-A SUMMARY (out-of-sample policy, LOO threshold selection) ==")
print(f"failing cells: {len(failing)} | useful: {useful} ({useful/len(failing):.1%}) | late: {late} | miss: {miss}")
print(f"healthy cells: {len(healthy)} | false alarms: {fa}")
print(f"median lead (useful): {med_lead}")
print(f"chosen thresholds: min {R.chosen_thr.min()}, max {R.chosen_thr.max()}, mode {R.chosen_thr.mode().tolist()}")
print(f"in-sample reference (2.60, full fleet): 15/16 useful (94%), 0 FA, median lead 55")
