# 15_residual_xgb.py - FAIR apples-to-apples: XGBoost with the SAME residual (delta-from-anchor)
# target the RNN uses. Identical FEATS, matched anchor set, LOCO, seed 0. Then pred = anchor + xgb_delta.
# Answers: is GRU's edge (esp. on hard cells VAH07/12/11) the ARCHITECTURE or just the residual framing?
import time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]
SEED = 0
PROG = BASE / "resxgb_progress.log"
def log(m):
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")

def main():
    open(PROG, "w").close(); log("start residual-xgb")
    # matched keys from the sequence dataset (identical test set to the sequence models)
    z = np.load(BASE / "sequence_dataset.npz", allow_pickle=True)
    cellz, midx, M = z["cell"], z["mission_idx"], z["M"]
    npz_keys = list(zip(cellz.tolist(), [int(x) for x in midx.tolist()]))
    matched = {k: set(kk for kk, mm in zip(npz_keys, M[:, i]) if mm > 0) for i, k in enumerate(HORIZONS)}

    # EXACT feature construction copied from 12_seq_models.py
    Dp = pd.read_parquet(BASE / "modeling_dataset_plus.parquet").sort_values(
        ["cell", "mission_idx"]).reset_index(drop=True)
    for k in HORIZONS:
        Dp[f"_y{k}"] = Dp.groupby("cell")["land_vmin"].shift(-k)
        Dp[f"_c{k}"] = Dp.groupby("cell")["clean"].shift(-k).fillna(False).astype(bool)
    g = Dp.groupby("cell")["land_vmin"]
    Dp["vmin_rm25"] = g.transform(lambda s: s.rolling(25, min_periods=5).mean())
    Dp["vmin_d10"] = g.transform(lambda s: s - s.shift(10))
    Dp["vmin_d25"] = g.transform(lambda s: s - s.shift(25))
    Dp["tmax_rm25"] = Dp.groupby("cell")["land_tmax"].transform(lambda s: s.rolling(25, min_periods=5).mean())
    FEATS = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale", "mission_idx", "age_days",
             "land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
             "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
             "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
             "soh_lka", "R20_1s_lka", "R60_1s_lka", "vmin_rm25", "vmin_d10", "vmin_d25", "tmax_rm25"]
    Dp["key"] = list(zip(Dp["cell"], Dp["mission_idx"].astype(int)))
    cells = sorted(Dp["cell"].unique().tolist())

    def mkx(seed):
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                            verbosity=0, random_state=seed)

    rows_overall, rows_cell = [], []
    for k in HORIZONS:
        ok = Dp["clean"] & Dp[f"_c{k}"] & Dp[f"_y{k}"].notna() & Dp["land_vmin"].notna()
        E = Dp[ok].reset_index(drop=True)
        carr = E["cell"].to_numpy()
        X = E[FEATS].to_numpy(float)
        anchor = E["land_vmin"].to_numpy(float)            # == RNN anchor (DYN[0] last step)
        y_abs = E[f"_y{k}"].to_numpy(float)
        y_res = y_abs - anchor                              # SAME residual target as the RNN
        keys = E["key"].tolist()
        pred_res = np.full(len(E), np.nan)
        for c in cells:
            tr = carr != c; te = carr == c
            if te.sum() == 0:
                continue
            mdl = mkx(SEED)
            mdl.fit(X[tr], y_res[tr])                       # fit on RESIDUAL
            pred_res[te] = mdl.predict(X[te])
        pred_abs = anchor + pred_res                        # back to absolute V_min
        # restrict to matched set; per-cell + overall MAE
        sel = np.array([keys[i] in matched[k] and not np.isnan(pred_abs[i]) for i in range(len(E))])
        yk = y_abs[sel]; pk = pred_abs[sel]; ck = carr[sel]
        mae = float(np.mean(np.abs(pk - yk))) * 1000
        rows_overall.append(dict(k=k, n=int(sel.sum()), resxgb_MAE=round(mae, 2)))
        for c in sorted(set(ck.tolist())):
            m = ck == c
            rows_cell.append(dict(cell=c, k=k, resxgb_MAE=round(float(np.mean(np.abs(pk[m] - yk[m]))) * 1000, 2)))
        log(f"k={k} n={int(sel.sum())} resxgb_MAE={round(mae,2)}")

    O = pd.DataFrame(rows_overall); C = pd.DataFrame(rows_cell)
    C.to_csv(BASE / "residual_xgb_percell.csv", index=False)

    # merge with the sequence-model results (GRU, absolute XGB) for head-to-head
    P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
    P["ae"] = (P["y_pred"] - P["y_true"]).abs() * 1000
    seq_overall = P.groupby(["model", "k"])["ae"].mean().unstack(0)   # overall MAE per k per model
    O = O.set_index("k")
    O["absxgb_MAE"] = seq_overall["xgb_lka"].round(2)
    O["gru_MAE"] = seq_overall["gru"].round(2)
    O["pers_MAE"] = [5.08, 16.36, 20.85, 26.57, 48.20]
    O.to_csv(BASE / "residual_xgb_results.csv")

    seq_cell = P.groupby(["model", "k", "cell"])["ae"].mean().reset_index()
    gru_c = seq_cell[seq_cell["model"] == "gru"].set_index(["k", "cell"])["ae"]
    absx_c = seq_cell[seq_cell["model"] == "xgb_lka"].set_index(["k", "cell"])["ae"]
    res_c = C.set_index(["k", "cell"])["resxgb_MAE"]

    with open(BASE / "resxgb_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("RESIDUAL-XGB (fair, same delta target as RNN) vs absolute-XGB vs GRU\n\n")
        fh.write("=== OVERALL MAE (mV), matched set ===\n")
        fh.write(O[["n", "resxgb_MAE", "absxgb_MAE", "gru_MAE", "pers_MAE"]].to_string() + "\n\n")
        hard = ["VAH07", "VAH12", "VAH11", "VAH26", "VAH10", "VAH09", "VAH06"]
        fh.write("=== HARD/EXTREME CELLS: MAE (mV) at k=10 and k=25 ===\n")
        fh.write(f"{'cell':8s}{'k':>4s}{'resXGB':>9s}{'absXGB':>9s}{'GRU':>9s}{'best':>8s}\n")
        for k in [10, 25]:
            for c in hard:
                try:
                    r = res_c.loc[(k, c)]; a = absx_c.loc[(k, c)]; gg = gru_c.loc[(k, c)]
                except KeyError:
                    continue
                best = min([("resXGB", r), ("absXGB", a), ("GRU", gg)], key=lambda x: x[1])[0]
                fh.write(f"{c:8s}{k:>4d}{r:>9.2f}{a:>9.2f}{gg:>9.2f}{best:>8s}\n")
            fh.write("\n")
        fh.write("READ: if resXGB ~ GRU on hard cells -> the win was the RESIDUAL FRAMING, not the architecture.\n")
        fh.write("      if GRU still << resXGB on VAH07 etc -> it is the SEQUENCE MODEL (temporal) that matters.\n")
    log("ALL DONE")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        with open(BASE / "resxgb_ERROR.txt", "w", encoding="utf-8") as fh:
            fh.write(repr(e) + "\n\n" + traceback.format_exc())
        try: log("ERROR " + repr(e))
        except Exception: pass
        raise
