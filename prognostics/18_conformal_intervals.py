# 18_conformal_intervals.py - Split-conformal UQ (leave-one-cell-out / CV+ style) on the XGBoost point model.
# Distribution-free prediction intervals; reports PICP vs nominal + mean interval width (MPIW).
# Writes results incrementally to CSV so partial progress survives a timeout.
import sys, traceback, csv
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR
sys.stdout.reconfigure(encoding="utf-8")

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]
LEVELS = [0.80, 0.90, 0.95]
SEED = 42

FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
         "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
         "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
         "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
         "soh_pct", "R20_1s", "R60_1s", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]

def conf_q(abs_res, level):
    n = len(abs_res)
    k = int(np.ceil((n + 1) * level))
    if k >= n:
        return np.inf
    return np.sort(abs_res)[k - 1]

def main():
    D = pd.read_parquet(BASE / "modeling_dataset.parquet")
    D = D.sort_values(["cell", "mission_idx"]).reset_index(drop=True)
    cells = sorted(D["cell"].unique())
    g = D.groupby("cell")["land_vmin"]
    D["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
    D["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
    D["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
    D["tmax_rm25"] = D.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())

    from xgboost import XGBRegressor
    def mk():
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            n_jobs=-1, verbosity=0, random_state=SEED)

    summ_path = BASE / "conformal_summary.csv"
    with open(summ_path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["k", "n", "level_nominal", "PICP", "MPIW_mV", "median_width_mV"])

    percell_rows = []
    for k in HORIZONS:
        yk = D.groupby("cell")["land_vmin"].shift(-k)
        ck = D.groupby("cell")["clean"].shift(-k).astype("boolean")
        ok = D["clean"] & ck.fillna(False) & yk.notna() & D["land_vmin"].notna()
        E = D[ok].copy()
        yv = yk[ok].to_numpy(float)
        carr = E["cell"].to_numpy()
        X = E[FEATS].to_numpy(float)

        pred = np.full(len(E), np.nan)
        for c in cells:
            tr = carr != c; te = carr == c
            if te.sum() == 0:
                continue
            m = mk(); m.fit(X[tr], yv[tr]); pred[te] = m.predict(X[te])
        res = yv - pred
        ares = np.abs(res)

        for level in LEVELS:
            width = np.full(len(E), np.nan)
            cov = np.zeros(len(E), dtype=bool)
            for c in cells:
                te = carr == c
                if te.sum() == 0:
                    continue
                cal = ares[carr != c]
                q = conf_q(cal, level)
                width[te] = 2 * q
                cov[te] = ares[te] <= q
            picp = float(np.mean(cov))
            mpiw = float(np.mean(width)) * 1000
            medw = float(np.median(width)) * 1000
            with open(summ_path, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([k, int(len(E)), level, round(picp, 4),
                                         round(mpiw, 1), round(medw, 1)])
            print("k=%3d level=%.2f  PICP=%.3f  MPIW=%.1f mV" % (k, level, picp, mpiw))

            # per-cell coverage at 0.90 for the interesting horizons
            if level == 0.90 and k in (25, 100):
                for c in cells:
                    te = carr == c
                    if te.sum() == 0:
                        continue
                    cal = ares[carr != c]
                    q = conf_q(cal, 0.90)
                    percell_rows.append(dict(k=k, cell=c, n=int(te.sum()),
                                             coverage_90=round(float(np.mean(ares[te] <= q)), 3),
                                             width_mV=round(2 * q * 1000, 1)))
        print("  --- horizon k=%d done ---" % k)

    pd.DataFrame(percell_rows).to_csv(BASE / "conformal_percell.csv", index=False)
    print("SAVED conformal_summary.csv + conformal_percell.csv")
    print("\n=== SUMMARY ===")
    print(pd.read_csv(summ_path).to_string(index=False))
    print("DONE")

try:
    main()
except Exception:
    traceback.print_exc()
    print("ERROR")
