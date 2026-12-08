# 17_shap_importance.py - TreeSHAP feature importance (via XGBoost pred_contribs, no shap pkg)
# Replicates the 09_m1_sanity.py LOCO XGBoost model at k=25 and computes mean|SHAP|.
import sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR
sys.stdout.reconfigure(encoding="utf-8")

BASE = WORK_DIR
K = 25
SEED = 42

def main():
    D = pd.read_parquet(BASE / "modeling_dataset.parquet")
    D = D.sort_values(["cell", "mission_idx"]).reset_index(drop=True)
    cells = sorted(D["cell"].unique())

    # history features (identical to 09)
    g = D.groupby("cell")["land_vmin"]
    D["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
    D["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
    D["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
    D["tmax_rm25"] = D.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())

    D["y"] = D.groupby("cell")["land_vmin"].shift(-K)
    D["cK"] = D.groupby("cell")["clean"].shift(-K).astype("boolean")

    FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
             "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
             "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
             "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
             "soh_pct", "R20_1s", "R60_1s", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]

    ok = D["clean"] & D["cK"].fillna(False) & D["y"].notna() & D["land_vmin"].notna()
    E = D[ok].reset_index(drop=True)
    yv = E["y"].to_numpy(float)
    carr = E["cell"].to_numpy()
    X = E[FEATS].to_numpy(float)
    print("rows=%d feats=%d cells=%d" % (len(E), len(FEATS), len(cells)))

    import xgboost as xgb
    from xgboost import XGBRegressor

    abs_sum = np.zeros(len(FEATS))
    n_tot = 0
    gain_sum = np.zeros(len(FEATS))
    n_folds = 0
    for c in cells:
        tr = carr != c
        te = carr == c
        if te.sum() == 0:
            continue
        mdl = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                           subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                           n_jobs=-1, verbosity=0, random_state=SEED)
        mdl.fit(X[tr], yv[tr])
        gain_sum += mdl.feature_importances_
        n_folds += 1
        booster = mdl.get_booster()
        dte = xgb.DMatrix(X[te], feature_names=[str(i) for i in range(len(FEATS))])
        contribs = booster.predict(dte, pred_contribs=True)  # (n_te, n_feats+1) last col = bias
        abs_sum += np.abs(contribs[:, :-1]).sum(axis=0)
        n_tot += te.sum()

    mean_abs_shap_V = abs_sum / n_tot
    shap_frac = mean_abs_shap_V / mean_abs_shap_V.sum()
    gain_mean = gain_sum / n_folds
    gain_frac = gain_mean / gain_mean.sum()

    res = pd.DataFrame({
        "feature": FEATS,
        "mean_abs_shap_mV": np.round(mean_abs_shap_V * 1000, 3),
        "shap_fraction": np.round(shap_frac, 4),
        "gain_fraction": np.round(gain_frac, 4),
    }).sort_values("shap_fraction", ascending=False).reset_index(drop=True)
    res.to_csv(BASE / "shap_importance_k25.csv", index=False)
    print("SAVED shap_importance_k25.csv")
    print(res.head(14).to_string(index=False))
    # explicit anchors of interest
    for f in ["land_vmin", "vmin_rm25", "land_ipk", "soh_pct", "R20_1s", "R60_1s"]:
        r = res[res["feature"] == f]
        if len(r):
            print("  %-10s shap_frac=%.4f  shap_mV=%.3f  gain_frac=%.4f" %
                  (f, r["shap_fraction"].iloc[0], r["mean_abs_shap_mV"].iloc[0], r["gain_fraction"].iloc[0]))
    print("DONE")

try:
    main()
except Exception:
    traceback.print_exc()
    print("ERROR")
