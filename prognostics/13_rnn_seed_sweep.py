# 13_rnn_seed_sweep.py - RNN seed-robustness check for the residual LSTM/GRU results.
# Re-runs the exact residual LSTM/GRU configuration of 12_sequence_models.py (h=64, 30 epochs, patience 6) for
# seeds 1 and 2 (full LOCO), then combines with seed 0 (reused from seqmodel_results.csv,
# already audited as self-consistent) -> 3-seed mean +/- std per (arch, horizon).
# Config is byte-identical to 12_seq_models.py so seed 0 is combinable.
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
NEW_SEEDS = [1, 2]
H = 64
BATCH = 256
LR = 1e-3
WD = 1e-5
MAX_EPOCHS = 30
PATIENCE = 6
VAL_FRAC = 0.15
CLIP = 5.0
ANCHOR = 0
torch.set_num_threads(4)
PROG = BASE / "rnn_seed_progress.log"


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


def mae_mv(y, p):
    return round(float(np.mean(np.abs(p - y))) * 1000, 2)


def run(rnn_type, seed, Xs, Xst, Y, M, cellz, midx, cells, F):
    pool = []
    for fi, tc in enumerate(cells):
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr = cellz != tc
        te = cellz == tc
        flat = Xs[tr].reshape(-1, F)
        mu = flat.mean(0); sd = flat.std(0) + 1e-6
        a_tr = Xs[tr][:, -1, ANCHOR].astype(float)
        a_te = Xs[te][:, -1, ANCHOR].astype(float)
        d_tr = Y[tr] - a_tr[:, None]
        vals = d_tr[M[tr] > 0]
        dmu = float(vals.mean()); dsd = float(vals.std() + 1e-6)
        Xtr = torch.tensor(((Xs[tr] - mu) / sd).astype(np.float32))
        Str = torch.tensor(Xst[tr])
        Ztr = torch.tensor(((d_tr - dmu) / dsd).astype(np.float32))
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
        best, best_state, bad = 1e9, None, 0
        for ep in range(MAX_EPOCHS):
            net.train()
            perm = np.random.permutation(ti)
            for s in range(0, len(perm), BATCH):
                bi = perm[s:s + BATCH]
                opt.zero_grad()
                loss = masked_mse(net(Xtr[bi], Str[bi]), Ztr[bi], Mtr[bi])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(masked_mse(net(Xv, Sv), Zv, Mv))
            sched.step(vl)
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
            pv = a_te[:, None] + (net(Xte, Ste).numpy() * dsd + dmu)
        yt, mt = Y[te], M[te]
        for ki, k in enumerate(HORIZONS):
            sel = mt[:, ki] > 0
            if sel.sum() == 0:
                continue
            for j in np.where(sel)[0]:
                pool.append((k, float(yt[j, ki]), float(pv[j, ki])))
        log(f"{rnn_type} seed{seed} fold {fi+1}/22 {tc}")
    dfp = pd.DataFrame(pool, columns=["k", "y", "p"])
    out = {}
    for k in HORIZONS:
        sub = dfp[dfp["k"] == k]
        out[k] = mae_mv(sub["y"].to_numpy(), sub["p"].to_numpy())
    return out


def main():
    open(PROG, "w").close()
    log("start rnn seed sweep")
    z = np.load(BASE / "sequence_dataset.npz", allow_pickle=True)
    Xs, Xst, Y, M = z["X_seq"], z["X_static"], z["Y"], z["M"]
    cellz, midx = z["cell"], z["mission_idx"]
    cells = sorted(set(cellz.tolist()))
    F = Xs.shape[2]

    # seed 0 reused from 12_sequence_models.py (same configuration)
    seq = pd.read_csv(BASE / "seqmodel_results.csv")
    raw = []
    for mdl in MODELS:
        for k in HORIZONS:
            v = seq[(seq["model"] == mdl) & (seq["k"] == k)]["MAE_mV"].iloc[0]
            raw.append(dict(model=mdl, seed=0, k=k, MAE_mV=float(v)))
    pd.DataFrame(raw).to_csv(BASE / "rnn_seed_raw.csv", index=False)
    log("seed 0 loaded from sequence-model results")

    for seed in NEW_SEEDS:
        for mdl in MODELS:
            t0 = time.time()
            out = run(mdl, seed, Xs, Xst, Y, M, cellz, midx, cells, F)
            for k in HORIZONS:
                raw.append(dict(model=mdl, seed=seed, k=k, MAE_mV=out[k]))
            pd.DataFrame(raw).to_csv(BASE / "rnn_seed_raw.csv", index=False)
            log(f"{mdl} seed{seed} DONE {out} ({(time.time()-t0)/60:.1f}m)")

    R = pd.DataFrame(raw)
    rows = []
    xgb = {k: float(seq[(seq["model"] == "xgb_lka") & (seq["k"] == k)]["MAE_mV"].iloc[0]) for k in HORIZONS}
    pers = {k: float(seq[(seq["model"] == "persistence") & (seq["k"] == k)]["MAE_mV"].iloc[0]) for k in HORIZONS}
    for mdl in MODELS:
        for k in HORIZONS:
            vals = R[(R["model"] == mdl) & (R["k"] == k)]["MAE_mV"].to_numpy()
            rows.append(dict(model=mdl, k=k, n_seeds=len(vals),
                             mean_MAE=round(vals.mean(), 2), std_MAE=round(vals.std(ddof=1), 2),
                             min_MAE=float(vals.min()), max_MAE=float(vals.max()),
                             xgb_MAE=xgb[k], pers_MAE=pers[k],
                             beats_xgb_mean=bool(vals.mean() < xgb[k]),
                             beats_xgb_worst=bool(vals.max() < xgb[k])))
    S = pd.DataFrame(rows)
    S.to_csv(BASE / "rnn_seed_summary.csv", index=False)
    with open(BASE / "rnn_seed_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("RNN SEED SWEEP SUMMARY (3 seeds: 0,1,2; h=64)\n\n")
        fh.write(S.to_string() + "\n\n")
        fh.write("beats_xgb_mean = mean RNN MAE < XGB; beats_xgb_worst = even worst seed < XGB.\n")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        with open(BASE / "rnn_seed_ERROR.txt", "w", encoding="utf-8") as fh:
            fh.write(repr(e) + "\n\n" + traceback.format_exc())
        try:
            log("ERROR " + repr(e))
        except Exception:
            pass
        raise
