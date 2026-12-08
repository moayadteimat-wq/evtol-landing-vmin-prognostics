# 09_baselines.py - multi-horizon LOCO baselines for landing V_min prediction
# Models: persistence | per-cell linear trend | XGBoost (leave-one-cell-out)
from pathlib import Path
import numpy as np
import pandas as pd

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]
W = 50  # linear-trend window

D = pd.read_parquet(BASE / "modeling_dataset.parquet")
D = D.sort_values(["cell", "mission_idx"]).reset_index(drop=True)

# past-only history features
g = D.groupby("cell")["land_vmin"]
D["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
D["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
D["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
D["tmax_rm25"] = D.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())

# horizon targets + clean flag at target
for k in HORIZONS:
    D[f"y{k}"] = D.groupby("cell")["land_vmin"].shift(-k)
    D[f"c{k}"] = D.groupby("cell")["clean"].shift(-k).astype("boolean")

# per-cell linear trend predictions (fit once per i, evaluate at all horizons)
for k in HORIZONS:
    D[f"lin{k}"] = np.nan
for cell, gg in D.groupby("cell"):
    idx = gg["mission_idx"].to_numpy(float)
    y = gg["land_vmin"].to_numpy(float)
    pos = gg.index.to_numpy()
    preds = {k: np.full(len(gg), np.nan) for k in HORIZONS}
    for i in range(len(gg)):
        a = max(0, i - W + 1)
        xi, yi = idx[a:i + 1], y[a:i + 1]
        m = ~np.isnan(yi)
        if m.sum() >= 10:
            p = np.polyfit(xi[m], yi[m], 1)
            for k in HORIZONS:
                preds[k][i] = p[0] * (idx[i] + k) + p[1]
        elif not np.isnan(y[i]):
            for k in HORIZONS:
                preds[k][i] = y[i]
    for k in HORIZONS:
        D.loc[pos, f"lin{k}"] = preds[k]
print("linear-trend predictions done", flush=True)

FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
         "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
         "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
         "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
         "soh_pct", "R20_1s", "R60_1s", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]

from xgboost import XGBRegressor
from config import DATA_DIR, WORK_DIR
def make_model():
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", n_jobs=-1, verbosity=0)

def metrics(y, p):
    e = p - y
    mae = float(np.mean(np.abs(e)))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    r2 = 1.0 - float(np.sum(e ** 2)) / float(np.sum((y - y.mean()) ** 2))
    return mae, rmse, r2

cells = sorted(D["cell"].unique())
rows, preds_out = [], []
imp_k25 = []
for k in HORIZONS:
    ok = D["clean"] & D[f"c{k}"].fillna(False) & D[f"y{k}"].notna() & D["land_vmin"].notna()
    E = D[ok].copy()
    gbm_pred = pd.Series(np.nan, index=E.index)
    for cell in cells:
        tr, te = E[E["cell"] != cell], E[E["cell"] == cell]
        if len(te) == 0:
            continue
        mdl = make_model()
        mdl.fit(tr[FEATS], tr[f"y{k}"])
        gbm_pred.loc[te.index] = mdl.predict(te[FEATS])
        if k == 25:
            imp_k25.append(pd.Series(mdl.feature_importances_, index=FEATS))
    y = E[f"y{k}"].to_numpy()
    res = dict(k=k, n=len(E))
    for name, p in [("pers", E["land_vmin"].to_numpy()),
                    ("lin", E[f"lin{k}"].to_numpy()),
                    ("gbm", gbm_pred.to_numpy())]:
        m = ~np.isnan(p)
        mae, rmse, r2 = metrics(y[m], p[m])
        res[f"{name}_MAE_mV"] = round(mae * 1000, 2)
        res[f"{name}_RMSE_mV"] = round(rmse * 1000, 2)
        res[f"{name}_R2"] = round(r2, 3)
    res["gbm_skill_vs_pers"] = round(1 - res["gbm_MAE_mV"] / res["pers_MAE_mV"], 3)
    rows.append(res)
    po = E[["cell", "mission_idx"]].copy()
    po["k"] = k
    po["y_true"] = y
    po["pers"] = E["land_vmin"].to_numpy()
    po["lin"] = E[f"lin{k}"].to_numpy()
    po["gbm"] = gbm_pred.to_numpy()
    preds_out.append(po)
    print(f"horizon k={k} done (n={len(E)})", flush=True)

R = pd.DataFrame(rows).set_index("k")
R.to_csv(BASE / "baseline_results.csv")
pd.concat(preds_out, ignore_index=True).to_parquet(BASE / "baseline_preds.parquet")
print("\n=== LOCO baselines: predict landing V_min at mission i+k ===")
print(R.to_string())
print("\nTop-10 XGBoost features (mean importance, k=25):")
print(pd.concat(imp_k25, axis=1).mean(axis=1).sort_values(ascending=False).head(10).round(4).to_string())
print("\nBASELINES DONE", flush=True)
