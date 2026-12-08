# 16_leave_one_protocol_out.py
# Leave-One-Protocol-Out (LOPO) generalisation study for landing V_min prediction.
# Mirrors 08_baselines.py EXACTLY (same data, features, targets, XGBoost config, mask)
# but replaces the leave-one-CELL-out loop with a leave-one-PROTOCOL-GROUP-out loop:
# for each operating-condition group G, train on all cells NOT in G, test on cells in G.
# This tests generalisation to an operating regime the model never saw in training.
# Compared head-to-head against the existing LOCO predictions (baseline_preds.parquet)
# on the SAME held-out (cell, mission) rows -> the delta is the cost of holding out the
# whole protocol rather than a single cell.
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]

D = pd.read_parquet(BASE / "modeling_dataset.parquet")
D = D.sort_values(["cell", "mission_idx"]).reset_index(drop=True)

# --- identical past-only history features as 08_baselines.py ---
g = D.groupby("cell")["land_vmin"]
D["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
D["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
D["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
D["tmax_rm25"] = D.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())

for k in HORIZONS:
    D[f"y{k}"] = D.groupby("cell")["land_vmin"].shift(-k)
    D[f"c{k}"] = D.groupby("cell")["clean"].shift(-k).astype("boolean")

FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
         "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
         "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
         "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
         "soh_pct", "R20_1s", "R60_1s", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]

def make_model():
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", n_jobs=-1, verbosity=0)

def mae_mv(y, p):
    m = ~np.isnan(p) & ~np.isnan(y)
    return float(np.mean(np.abs(p[m] - y[m]))) * 1000.0

# ----- assign each cell to ONE protocol group (derive from static params vs baseline) -----
# baseline values in the dataset:
BASE_VALS = dict(amb_C=25.0, eoc_V=4.2, chg_C=1.0, p_scale=1.0, cruise_s_nom=800.0)
def cell_static(cell_df):
    return {k: float(pd.to_numeric(cell_df[k]).round(4).mode().iloc[0]) for k in BASE_VALS}

def assign_group(sv):
    # tolerance-based comparison; each varied cell deviates on exactly one axis
    if abs(sv["amb_C"] - 25.0) > 0.5:            return "temperature"
    if abs(sv["eoc_V"] - 4.2) > 0.01:            return "eoc_voltage"
    if abs(sv["chg_C"] - 1.0) > 0.05:            return "charge_current"
    if abs(sv["p_scale"] - 1.0) > 0.01:          return "power_reduction"
    if abs(sv["cruise_s_nom"] - 800.0) > 1.0:    return "cruise_time"
    return "baseline"

cell_group = {}
static_tbl = []
for cell, gg in D.groupby("cell"):
    sv = cell_static(gg)
    grp = assign_group(sv)
    cell_group[cell] = grp
    static_tbl.append(dict(cell=cell, group=grp, **sv))
D["group"] = D["cell"].map(cell_group)
static_df = pd.DataFrame(static_tbl).sort_values(["group", "cell"])
static_df.to_csv(BASE / "lopo_cell_groups.csv", index=False)
print("=== cell -> protocol group ===", flush=True)
print(static_df.to_string(index=False), flush=True)
groups = sorted(D["group"].unique())
print("\ngroup sizes:", {gp: (static_df["group"] == gp).sum() for gp in groups}, flush=True)

# ----- LOPO loop: for each horizon, hold out each protocol group -----
lopo_rows = []
for k in HORIZONS:
    ok = D["clean"] & D[f"c{k}"].fillna(False) & D[f"y{k}"].notna() & D["land_vmin"].notna()
    E = D[ok].copy()
    gbm_pred = pd.Series(np.nan, index=E.index)
    for grp in groups:
        tr = E[E["group"] != grp]
        te = E[E["group"] == grp]
        if len(te) == 0:
            continue
        mdl = make_model()
        mdl.fit(tr[FEATS], tr[f"y{k}"])
        gbm_pred.loc[te.index] = mdl.predict(te[FEATS])
    E["gbm_lopo"] = gbm_pred.to_numpy()
    lopo_rows.append(E[["cell", "group", "mission_idx", "land_vmin", f"y{k}", "gbm_lopo"]]
                     .rename(columns={f"y{k}": "y_true"}).assign(k=k))
    print(f"LOPO horizon k={k} done (n={len(E)})", flush=True)

LP = pd.concat(lopo_rows, ignore_index=True)
LP.to_parquet(BASE / "lopo_preds.parquet")

# ----- bring in LOCO predictions on the SAME rows for a fair head-to-head -----
LOCO = pd.read_parquet(BASE / "baseline_preds.parquet")[["cell", "mission_idx", "k", "gbm"]] \
        .rename(columns={"gbm": "gbm_loco"})
M = LP.merge(LOCO, on=["cell", "mission_idx", "k"], how="inner")

# ===== (A) pooled-by-horizon: LOPO vs LOCO vs persistence =====
outA = []
for k in HORIZONS:
    s = M[M["k"] == k]
    outA.append(dict(
        k=k, n=len(s),
        pers_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["land_vmin"].to_numpy()), 2),
        gbm_LOCO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_loco"].to_numpy()), 2),
        gbm_LOPO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_lopo"].to_numpy()), 2),
    ))
A = pd.DataFrame(outA)
A["delta_LOPO_minus_LOCO_mV"] = (A["gbm_LOPO_MAE_mV"] - A["gbm_LOCO_MAE_mV"]).round(2)
A["LOPO_skill_vs_pers"] = (1 - A["gbm_LOPO_MAE_mV"] / A["pers_MAE_mV"]).round(3)
A["LOCO_skill_vs_pers"] = (1 - A["gbm_LOCO_MAE_mV"] / A["pers_MAE_mV"]).round(3)
A.to_csv(BASE / "lopo_by_horizon.csv", index=False)

# ===== (B) per-protocol at each horizon =====
outB = []
for k in HORIZONS:
    for grp in groups:
        s = M[(M["k"] == k) & (M["group"] == grp)]
        if len(s) == 0:
            continue
        outB.append(dict(
            k=k, group=grp, n_cells=s["cell"].nunique(), n=len(s),
            pers_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["land_vmin"].to_numpy()), 2),
            gbm_LOCO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_loco"].to_numpy()), 2),
            gbm_LOPO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_lopo"].to_numpy()), 2),
        ))
B = pd.DataFrame(outB)
B["delta_mV"] = (B["gbm_LOPO_MAE_mV"] - B["gbm_LOCO_MAE_mV"]).round(2)
B["LOPO_skill_vs_pers"] = (1 - B["gbm_LOPO_MAE_mV"] / B["pers_MAE_mV"]).round(3)
B.to_csv(BASE / "lopo_by_protocol.csv", index=False)

# ===== (C) per-cell LOPO vs LOCO (so we can report VAH07 etc.) =====
outC = []
for k in HORIZONS:
    for cell in sorted(M["cell"].unique()):
        s = M[(M["k"] == k) & (M["cell"] == cell)]
        if len(s) == 0:
            continue
        outC.append(dict(
            k=k, cell=cell, group=s["group"].iloc[0], n=len(s),
            gbm_LOCO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_loco"].to_numpy()), 2),
            gbm_LOPO_MAE_mV=round(mae_mv(s["y_true"].to_numpy(), s["gbm_lopo"].to_numpy()), 2),
        ))
C = pd.DataFrame(outC)
C["delta_mV"] = (C["gbm_LOPO_MAE_mV"] - C["gbm_LOCO_MAE_mV"]).round(2)
C.to_csv(BASE / "lopo_by_cell.csv", index=False)

pd.set_option("display.width", 200)
print("\n=== (A) POOLED BY HORIZON: LOPO vs LOCO vs persistence ===")
print(A.to_string(index=False))
print("\n=== (B) PER-PROTOCOL @ k=25 (decision-relevant horizon) ===")
print(B[B["k"] == 25].sort_values("gbm_LOPO_MAE_mV").to_string(index=False))
print("\n=== (C) SAFETY-CRITICAL CELL VAH07 (eoc_voltage group), LOPO vs LOCO ===")
print(C[C["cell"] == "VAH07"].to_string(index=False))
print("\nLOPO DONE", flush=True)
