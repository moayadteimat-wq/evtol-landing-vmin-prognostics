# 10_gbm_seed_sweep.py - seed-robustness sweep to freeze Ch4.1 baseline numbers.
# For seeds x horizons, run LOCO XGBoost with BOTH interpolated and
# last-known-anchor (lka) SOH/R features; report mean +/- std per horizon.
# Persistence is deterministic (computed once). Also persists
# modeling_dataset_plus.parquet (history + targets + lka feats) for reuse.
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
CACHE, CLEAN = BASE / "cache", BASE / "clean"
HORIZONS = [1, 10, 25, 50, 100]
SEEDS = [0, 1, 2, 3, 42]
PROG = BASE / "m1_seed_progress.log"

FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
         "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
         "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
         "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
         "soh_pct", "R20_1s", "R60_1s", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]
SWAP = {"soh_pct": "soh_lka", "R20_1s": "R20_1s_lka", "R60_1s": "R60_1s_lka"}
FEATS_LKA = [SWAP.get(f, f) for f in FEATS]


def log(m):
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(str(m) + "\n")


def build():
    D = pd.read_parquet(BASE / "modeling_dataset.parquet").sort_values(
        ["cell", "mission_idx"]).reset_index(drop=True)
    cells = sorted(D["cell"].unique())
    g = D.groupby("cell")["land_vmin"]
    D["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
    D["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
    D["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
    D["tmax_rm25"] = D.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())
    for k in HORIZONS:
        D[f"y{k}"] = D.groupby("cell")["land_vmin"].shift(-k)
        D[f"c{k}"] = D.groupby("cell")["clean"].shift(-k).astype("boolean")

    RES = pd.read_csv(CLEAN / "resistance_all.csv")
    D["soh_lka"] = np.nan
    D["R20_1s_lka"] = np.nan
    D["R60_1s_lka"] = np.nan
    for cell in cells:
        sel = (D["cell"] == cell).to_numpy()
        gi = D.loc[sel, "gidx1"].to_numpy(float)
        ev = pd.read_csv(CLEAN / f"{cell}_events.csv").sort_values("t_start").reset_index(drop=True)
        ev["gidx1"] = np.arange(1, len(ev) + 1)
        raw = pd.read_parquet(CACHE / f"{cell}.parquet", columns=["time_s", "Ecell_V"])
        raw = raw[~raw["time_s"].duplicated(keep="first")].reset_index(drop=True)
        raw["Ecell_V"] = raw["Ecell_V"].where(raw["Ecell_V"] <= 4.4).interpolate(limit_direction="both")
        t = raw["time_s"].to_numpy(float)
        V = raw["Ecell_V"].to_numpy(float)
        cap = ev[ev["type"] == "captest"].copy()
        if len(cap):
            ix = np.clip(np.searchsorted(t, cap["t_start"].to_numpy()), 0, len(t) - 1)
            cap["v_start"] = V[ix]
        anch = cap[cap["v_start"] >= 4.15] if len(cap) else cap
        if len(anch) < 2:
            anch = cap
        if len(anch) >= 2:
            ax = anch["gidx1"].to_numpy(float)
            ay = anch["q_mAh"].to_numpy(float)
            denom = ay[0]
            j = np.clip(np.searchsorted(ax, gi, side="right") - 1, 0, len(ax) - 1)
            D.loc[sel, "soh_lka"] = ay[j] / denom * 100.0
        rs = RES[RES["cell"] == cell].sort_values("gidx1")
        if len(rs) >= 2:
            rx = rs["gidx1"].to_numpy(float)
            for col in ["R20_1s", "R60_1s"]:
                if col in rs.columns:
                    ry = rs[col].to_numpy(float)
                    j = np.clip(np.searchsorted(rx, gi, side="right") - 1, 0, len(rx) - 1)
                    D.loc[sel, f"{col}_lka"] = ry[j]
        log(f"lka {cell}")
    D.to_parquet(BASE / "modeling_dataset_plus.parquet")
    log("built + saved modeling_dataset_plus.parquet")
    return D, cells


def main():
    open(PROG, "w").close()
    log("start")
    from xgboost import XGBRegressor
    D, cells = build()

    def mk(seed):
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            n_jobs=-1, verbosity=0, random_state=seed)

    def mae_loco(E, feats, yv, seed):
        pred = np.full(len(E), np.nan)
        carr = E["cell"].to_numpy()
        X = E[feats].to_numpy(float)
        for c in cells:
            tr = carr != c
            te = carr == c
            if te.sum() == 0:
                continue
            m = mk(seed)
            m.fit(X[tr], yv[tr])
            pred[te] = m.predict(X[te])
        mm = ~np.isnan(pred)
        e = pred[mm] - yv[mm]
        return float(np.mean(np.abs(e))) * 1000, float(np.sqrt(np.mean(e ** 2))) * 1000

    Es, pers = {}, {}
    for k in HORIZONS:
        ok = D["clean"] & D[f"c{k}"].fillna(False) & D[f"y{k}"].notna() & D["land_vmin"].notna()
        E = D[ok].reset_index(drop=True)
        Es[k] = E
        yv = E[f"y{k}"].to_numpy(float)
        pv = E["land_vmin"].to_numpy(float)
        pers[k] = round(float(np.mean(np.abs(pv - yv))) * 1000, 2)

    raw = []
    for seed in SEEDS:
        for k in HORIZONS:
            E = Es[k]
            yv = E[f"y{k}"].to_numpy(float)
            mi, ri = mae_loco(E, FEATS, yv, seed)
            ml, rl = mae_loco(E, FEATS_LKA, yv, seed)
            raw.append(dict(seed=seed, k=k, n=int(len(E)), pers_MAE_mV=pers[k],
                            interp_MAE_mV=round(mi, 2), interp_RMSE_mV=round(ri, 2),
                            lka_MAE_mV=round(ml, 2), lka_RMSE_mV=round(rl, 2)))
            log(f"seed={seed} k={k} interp={round(mi, 2)} lka={round(ml, 2)}")
        pd.DataFrame(raw).to_csv(BASE / "m1_seed_sweep_raw.csv", index=False)

    R = pd.DataFrame(raw)
    rows = []
    for k in HORIZONS:
        sub = R[R["k"] == k]
        rows.append(dict(
            k=k, n=int(sub["n"].iloc[0]), pers_MAE_mV=pers[k],
            interp_mean=round(sub["interp_MAE_mV"].mean(), 2),
            interp_std=round(sub["interp_MAE_mV"].std(ddof=1), 2),
            interp_min=float(sub["interp_MAE_mV"].min()), interp_max=float(sub["interp_MAE_mV"].max()),
            lka_mean=round(sub["lka_MAE_mV"].mean(), 2),
            lka_std=round(sub["lka_MAE_mV"].std(ddof=1), 2),
            lka_min=float(sub["lka_MAE_mV"].min()), lka_max=float(sub["lka_MAE_mV"].max()),
            lka_skill_vs_pers=round(1 - sub["lka_MAE_mV"].mean() / pers[k], 3)))
    S = pd.DataFrame(rows)
    S.to_csv(BASE / "m1_seed_sweep_summary.csv", index=False)
    with open(BASE / "m1_seed_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("SEED SWEEP SUMMARY\n\n=== raw (per seed x horizon) ===\n")
        fh.write(R.to_string() + "\n\n=== summary (MAE in mV, mean +/- std over seeds) ===\n")
        fh.write(S.to_string() + "\n")
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        with open(BASE / "m1_seed_ERROR.txt", "w", encoding="utf-8") as fh:
            fh.write(repr(e) + "\n\n" + traceback.format_exc())
        try:
            log("ERROR " + repr(e))
        except Exception:
            pass
        raise
