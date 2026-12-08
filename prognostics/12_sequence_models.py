# 12_sequence_models.py
# LSTM & GRU under LOCO, multi-horizon, RESIDUAL formulation.
# The model predicts the DELTA from the anchor mission's landing V_min (last
# timestep), so pred = anchor + delta. Persistence == delta 0, a strong prior.
# Fair comparison: XGBoost-lka (seed 0) + persistence evaluated on the SAME
# anchor set (sequence_dataset.npz). Per-fold input + delta standardization on
# TRAIN cells only; early stopping on 15% val; weight decay + grad clip.
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]
MODELS = ["gru", "lstm"]
H = 64
BATCH = 256
LR = 1e-3
WD = 1e-5
MAX_EPOCHS = 30
PATIENCE = 6
VAL_FRAC = 0.15
CLIP = 5.0
SEED = 0
ANCHOR = 0   # DYN[0] == "land_vmin" raw volts at anchor timestep
torch.set_num_threads(4)
PROG = BASE / "seqmodel_progress.log"


def log(m):
    with open(PROG, "a", encoding="utf-8") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")


def masked_mse(p, y, m):
    se = ((p - y) ** 2) * m
    return se.sum() / torch.clamp(m.sum(), min=1.0)


class SeqNet(nn.Module):
    def __init__(self, fdyn, fstat, rnn="lstm", h=H, k=5, p=0.15):
        super().__init__()
        R = nn.LSTM if rnn == "lstm" else nn.GRU
        self.rnn = R(fdyn, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + fstat, 64), nn.ReLU(),
                                  nn.Dropout(p), nn.Linear(64, k))

    def forward(self, x, s):
        o, hid = self.rnn(x)
        hn = hid[0] if isinstance(hid, tuple) else hid
        return self.head(torch.cat([hn[-1], s], 1))


def metrics(y, p):
    e = p - y
    mae = float(np.mean(np.abs(e)))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    r2 = 1.0 - float(np.sum(e ** 2)) / (float(np.sum((y - y.mean()) ** 2)) + 1e-12)
    return mae, rmse, r2


def main():
    open(PROG, "w").close()
    log("start (clean residual v2)")
    z = np.load(BASE / "sequence_dataset.npz", allow_pickle=True)
    Xs, Xst, Y, M = z["X_seq"], z["X_static"], z["Y"], z["M"]
    cellz, midx = z["cell"], z["mission_idx"]
    cells = sorted(set(cellz.tolist()))
    F = Xs.shape[2]
    anchor_all = Xs[:, ANCHOR].astype(float) if False else Xs[:, -1, ANCHOR].astype(float)
    npz_keys = list(zip(cellz.tolist(), [int(x) for x in midx.tolist()]))
    key2anchor = dict(zip(npz_keys, anchor_all))
    matched = {k: set(kk for kk, mm in zip(npz_keys, M[:, i]) if mm > 0)
               for i, k in enumerate(HORIZONS)}
    log(f"data X_seq={Xs.shape} cells={len(cells)} anchor[min,max]={anchor_all.min():.3f},{anchor_all.max():.3f}")

    results, perfold, preds = [], [], []

    # ---------- XGBoost-lka matched (seed 0) + persistence ----------
    from xgboost import XGBRegressor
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

    def mkx(seed):
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                            verbosity=0, random_state=seed)

    for k in HORIZONS:
        ok = Dp["clean"] & Dp[f"_c{k}"] & Dp[f"_y{k}"].notna() & Dp["land_vmin"].notna()
        E = Dp[ok].reset_index(drop=True)
        carr = E["cell"].to_numpy()
        X = E[FEATS].to_numpy(float)
        yv = E[f"_y{k}"].to_numpy(float)
        keys = E["key"].tolist()
        pred = np.full(len(E), np.nan)
        for c in cells:
            tr = carr != c
            te = carr == c
            if te.sum() == 0:
                continue
            mdl = mkx(SEED)
            mdl.fit(X[tr], yv[tr])
            pred[te] = mdl.predict(X[te])
        yk, pk, pak = [], [], []
        for i in range(len(E)):
            if keys[i] in matched[k] and not np.isnan(pred[i]):
                yk.append(yv[i]); pk.append(pred[i]); pak.append(key2anchor[keys[i]])
                preds.append(dict(model="xgb_lka", cell=keys[i][0], mission_idx=keys[i][1],
                                  k=k, y_true=yv[i], y_pred=float(pred[i])))
        yk, pk, pak = np.array(yk), np.array(pk), np.array(pak)
        mae, rmse, r2 = metrics(yk, pk)
        results.append(dict(model="xgb_lka", k=k, n=len(yk),
                            MAE_mV=round(mae * 1000, 2), RMSE_mV=round(rmse * 1000, 2), R2=round(r2, 3)))
        mae2, rmse2, r22 = metrics(yk, pak)
        results.append(dict(model="persistence", k=k, n=len(yk),
                            MAE_mV=round(mae2 * 1000, 2), RMSE_mV=round(rmse2 * 1000, 2), R2=round(r22, 3)))
        log(f"xgb+pers k={k} n={len(yk)} xgb={results[-2]['MAE_mV']} pers={results[-1]['MAE_mV']}")
    pd.DataFrame(results).to_csv(BASE / "seqmodel_results.csv", index=False)
    pd.DataFrame(preds).to_parquet(BASE / "seqmodel_preds.parquet")
    log("XGB + persistence DONE")

    # ---------- RNN (residual) ----------
    def run_arch(rnn_type):
        t0 = time.time()
        pool = []
        for fi, tc in enumerate(cells):
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            tr = cellz != tc
            te = cellz == tc
            flat = Xs[tr].reshape(-1, F)
            mu = flat.mean(0); sd = flat.std(0) + 1e-6
            a_tr = anchor_all[tr]; a_te = anchor_all[te]
            d_tr = Y[tr] - a_tr[:, None]            # residual target (volts)
            d_te = Y[te] - a_te[:, None]
            vals = d_tr[M[tr] > 0]
            dmu = float(vals.mean()); dsd = float(vals.std() + 1e-6)
            Xtr = torch.tensor(((Xs[tr] - mu) / sd).astype(np.float32))
            Str = torch.tensor(Xst[tr])
            Ztr = torch.tensor(((d_tr - dmu) / dsd).astype(np.float32))   # standardized delta
            Mtr = torch.tensor(M[tr])
            Xte = torch.tensor(((Xs[te] - mu) / sd).astype(np.float32))
            Ste = torch.tensor(Xst[te])
            n = Xtr.shape[0]
            idx = np.random.permutation(n)
            nval = max(1, int(VAL_FRAC * n))
            vi, ti = idx[:nval], idx[nval:]
            Xv, Sv, Zv, Mv = Xtr[vi], Str[vi], Ztr[vi], Mtr[vi]
            net = SeqNet(F, Xst.shape[1], rnn=rnn_type)
            opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
            best, best_state, bad, used = 1e9, None, 0, 0
            for ep in range(MAX_EPOCHS):
                net.train()
                perm = np.random.permutation(ti)
                for s in range(0, len(perm), BATCH):
                    bi = perm[s:s + BATCH]
                    opt.zero_grad()
                    out = net(Xtr[bi], Str[bi])
                    loss = masked_mse(out, Ztr[bi], Mtr[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    vl = float(masked_mse(net(Xv, Sv), Zv, Mv))
                sched.step(vl)
                used = ep + 1
                if vl < best - 1e-5:
                    best = vl
                    best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                if bad >= PATIENCE:
                    break
            if best_state:
                net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                dz = net(Xte, Ste).numpy()             # standardized delta
            pv = a_te[:, None] + (dz * dsd + dmu)        # pred V_min = anchor + delta
            te_idx = np.where(te)[0]
            yt_all, mt_all = Y[te], M[te]
            for ki, k in enumerate(HORIZONS):
                sel = mt_all[:, ki] > 0
                if sel.sum() == 0:
                    continue
                yy, pp = yt_all[sel, ki], pv[sel, ki]
                perfold.append(dict(model=rnn_type, cell=tc, k=k, n=int(sel.sum()),
                                    MAE_mV=round(float(np.mean(np.abs(pp - yy))) * 1000, 2)))
                for j in np.where(sel)[0]:
                    pool.append((tc, int(midx[te_idx[j]]), k, float(yt_all[j, ki]), float(pv[j, ki])))
            log(f"{rnn_type} fold {fi+1}/22 {tc} ep={used} ({(time.time()-t0)/60:.1f}m)")
            pd.DataFrame(perfold).to_csv(BASE / "seqmodel_perfold.csv", index=False)
        dfp = pd.DataFrame(pool, columns=["cell", "mission_idx", "k", "y_true", "y_pred"])
        for k in HORIZONS:
            sub = dfp[dfp["k"] == k]
            mae, rmse, r2 = metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
            results.append(dict(model=rnn_type, k=k, n=len(sub),
                                MAE_mV=round(mae * 1000, 2), RMSE_mV=round(rmse * 1000, 2), R2=round(r2, 3)))
        for r in dfp.itertuples(index=False):
            preds.append(dict(model=rnn_type, cell=r.cell, mission_idx=r.mission_idx,
                              k=r.k, y_true=r.y_true, y_pred=r.y_pred))
        pd.DataFrame(results).to_csv(BASE / "seqmodel_results.csv", index=False)
        pd.DataFrame(preds).to_parquet(BASE / "seqmodel_preds.parquet")
        log(f"{rnn_type} DONE in {(time.time()-t0)/60:.1f}m")

    for mdl in MODELS:
        run_arch(mdl)

    R = pd.DataFrame(results)
    R.to_csv(BASE / "seqmodel_results.csv", index=False)
    piv = R.pivot_table(index="k", columns="model", values="MAE_mV")
    with open(BASE / "seqmodel_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("Sequence models summary (residual formulation)\n\n=== MAE (mV) by model x horizon (matched set) ===\n")
        fh.write(piv.to_string() + "\n\n")
        if "persistence" in piv.columns:
            for mdl in [c for c in piv.columns if c != "persistence"]:
                fh.write(f"skill vs persistence ({mdl}):\n")
                fh.write((1 - piv[mdl] / piv["persistence"]).round(3).to_string() + "\n\n")
        fh.write("frozen full-set lka XGB (5-seed mean): k1=8.27 k10=16.44 k25=18.70 k50=20.13 k100=29.15\n")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        with open(BASE / "seqmodel_ERROR.txt", "w", encoding="utf-8") as fh:
            fh.write(repr(e) + "\n\n" + traceback.format_exc())
        try:
            log("ERROR " + repr(e))
        except Exception:
            pass
        raise
