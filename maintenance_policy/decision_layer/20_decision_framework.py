# 20_decision_framework.py - maintenance decision framework (RQ3 -> policy).
# COMBINED multi-horizon alarm: at anchor i, fire if ANY forecast V_min(i+k) <= threshold over k in H.
# A warning is USEFUL only if it gives actionable lead (lead >= L_MIN missions to schedule maintenance).
# Cost framing: fleet cost = C_miss * (missed functional failures) + C_FA * (false-alarm cells).
# Sweep threshold; compare GRU vs XGBoost; find cost-optimal policy. Uses the sequence-model predictions.
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
H = [10, 25, 50]              # horizon set for the combined alarm
L_MIN = 10                    # actionable lead-time (missions needed to schedule maintenance)
VIOL_THR = 2.55              # the functional-failure definition (fixed)
MODELS = ["gru", "xgb_lka"]
THR_GRID = np.round(np.arange(2.50, 2.631, 0.005), 3)

# ---- true functional onset per cell at the violation threshold ----
D = pd.read_parquet(BASE / "modeling_dataset_plus.parquet")
D = D[D["clean"] & D["land_vmin"].notna()].sort_values(["cell", "mission_idx"])
cells = sorted(D["cell"].unique().tolist())
onset = {}
for c in cells:
    s = D[D["cell"] == c]
    viol = s[s["land_vmin"] <= VIOL_THR]
    onset[c] = int(viol["mission_idx"].min()) if len(viol) else None
viol_cells = [c for c in cells if onset[c] is not None]
nonviol_cells = [c for c in cells if onset[c] is None]
n_viol = len(viol_cells)

# ---- predictions pivoted: (model, cell, mission_idx) x k ----
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
P = P[P["k"].isin(H)]
piv = {m: P[P.model == m].pivot_table(index=["cell", "mission_idx"], columns="k", values="y_pred")
       for m in MODELS}

def first_alarm(model, thr, c):
    """earliest mission_idx where ANY horizon forecast <= thr (combined alarm)."""
    sub = piv[model]
    if c not in sub.index.get_level_values(0):
        return None
    cc = sub.loc[c]
    fire = (cc <= thr).any(axis=1)        # any horizon triggers
    hit = cc.index[fire.values]
    return int(hit.min()) if len(hit) else None

def evaluate(model, thr):
    useful, missed, lates, leads = 0, 0, 0, []
    for c in viol_cells:
        fa = first_alarm(model, thr, c)
        if fa is None:
            missed += 1
        else:
            lead = onset[c] - fa
            if lead >= L_MIN:
                useful += 1; leads.append(lead)
            elif lead >= 0:
                lates += 1            # detected but too late to act -> not useful
            else:
                lates += 1            # alarm after violation
    false_cells = sum(first_alarm(model, thr, c) is not None for c in nonviol_cells)
    return dict(useful=useful, missed=n_viol - useful, false_cells=false_cells,
                detect_rate=round(useful / n_viol, 3),
                median_lead=int(np.median(leads)) if leads else None)

# ---- sweep threshold ----
rows = []
for m in MODELS:
    for thr in THR_GRID:
        r = evaluate(m, thr); r.update(model=m, threshold=thr); rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(BASE / "decision_sweep.csv", index=False)

# ---- cost optimisation for a few C_miss : C_FA ratios ----
ratios = [10, 30, 100]   # cost of a missed functional failure relative to a false alarm
best_rows = []
for m in MODELS:
    sub = R[R.model == m]
    for ratio in ratios:
        cost = ratio * sub["missed"] + 1.0 * sub["false_cells"]
        j = int(np.argmin(cost.values))
        rr = sub.iloc[j]
        best_rows.append(dict(model=m, ratio=f"{ratio}:1", opt_threshold=rr["threshold"],
                              detect_rate=rr["detect_rate"], missed=int(rr["missed"]),
                              false_cells=int(rr["false_cells"]), median_lead=rr["median_lead"],
                              fleet_cost=round(float(cost.values[j]), 1)))
B = pd.DataFrame(best_rows); B.to_csv(BASE / "decision_optimal_policy.csv", index=False)

print(f"Functional-failure threshold = {VIOL_THR} V | violating cells = {n_viol}/22 | "
      f"combined horizons = {H} | actionable lead L_MIN = {L_MIN}")
print("\n=== detection vs false-alarms at selected thresholds (combined alarm) ===")
for thr in [2.55, 2.58, 2.60, 2.62]:
    for m in MODELS:
        r = R[(R.model == m) & (R.threshold == thr)].iloc[0]
        print(f"  thr={thr} {m:8s}: detect {int(r['useful'])}/{n_viol} ({r['detect_rate']*100:.0f}%), "
              f"false-alarm cells {int(r['false_cells'])}/{len(nonviol_cells)}, median lead {r['median_lead']}")
print("\n=== cost-optimal policy (per model, per C_miss:C_FA ratio) ===")
print(B.to_string(index=False))

# ================= FIGURE =================
C = {"gru": "#1a73e8", "xgb_lka": "#e8710a"}
NM = {"gru": "GRU", "xgb_lka": "XGBoost"}
fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.2))

# Panel A: detection vs false-alarm cells, parametric in threshold (operating curve)
for m in MODELS:
    sub = R[R.model == m].sort_values("false_cells")
    axA.plot(sub["false_cells"], sub["detect_rate"] * 100, "-", color=C[m], alpha=0.4, lw=1.5)
    axA.scatter(sub["false_cells"], sub["detect_rate"] * 100, color=C[m], s=18, alpha=0.5)
for thr in [2.55, 2.60, 2.62]:
    for m in MODELS:
        r = R[(R.model == m) & (R.threshold == thr)].iloc[0]
        axA.scatter(r["false_cells"], r["detect_rate"] * 100, color=C[m], s=110, ec="black", zorder=5)
        axA.annotate(f"{thr}", (r["false_cells"], r["detect_rate"] * 100),
                     textcoords="offset points", xytext=(5, 5), fontsize=7, color=C[m])
axA.plot([], [], "o-", color=C["gru"], label="GRU")
axA.plot([], [], "o-", color=C["xgb_lka"], label="XGBoost")
axA.set_xlabel(f"False-alarm cells (of {len(nonviol_cells)} healthy)")
axA.set_ylabel(f"Useful detection rate (%)  [lead ≥ {L_MIN}]")
axA.set_title("(a) Operating curve: detection vs false alarms\n(labels = violation threshold, V)")
axA.grid(alpha=0.25); axA.legend(fontsize=9, loc="lower right")

# Panel B: useful-detection rate vs threshold; markers where each model starts false-alarming
for m in MODELS:
    sub = R[R.model == m].sort_values("threshold")
    axB.plot(sub["threshold"], sub["detect_rate"] * 100, "-o", color=C[m], ms=3.5, label=NM[m])
for m, yy in [("gru", 107), ("xgb_lka", 103)]:
    sub = R[R.model == m].sort_values("threshold")
    fa_thr = sub[sub["false_cells"] > 0]["threshold"].values
    axB.scatter(fa_thr, [yy] * len(fa_thr), color=C[m], marker="v", s=22, clip_on=False)
axB.text(2.50, 110, "▼ = threshold where model raises false alarms", fontsize=7.5, color="#555")
gru_260 = R[(R.model == "gru") & (R.threshold == 2.60)].iloc[0]
axB.scatter(2.60, gru_260["detect_rate"] * 100, marker="*", s=320, color="#1a73e8", ec="black", zorder=6)
axB.annotate("recommended policy:\nGRU @ 2.60 V\n94% detection, 0 false alarms\nmedian lead ~55 missions",
             (2.60, gru_260["detect_rate"] * 100), textcoords="offset points", xytext=(-12, -78),
             fontsize=8, color="#1a73e8", arrowprops=dict(arrowstyle="->", color="#1a73e8"))
axB.set_xlabel("Alarm threshold (V)")
axB.set_ylabel(f"Useful detection rate (%)  [lead ≥ {L_MIN}]")
axB.set_title("(b) Detection vs threshold  (GRU reaches 94% before it false-alarms)")
axB.grid(alpha=0.25); axB.legend(fontsize=9, loc="center right"); axB.set_ylim(0, 112)
fig.tight_layout(); fig.savefig(FIG / "ch5_decision_framework.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("\nSaved -> decision_sweep.csv, decision_optimal_policy.csv, figures/ch5_decision_framework.png")
