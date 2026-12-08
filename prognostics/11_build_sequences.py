# 11_build_sequences.py - windowed sequence dataset for LSTM/GRU (sequence-model stage).
# One sample = W consecutive missions ending at a clean anchor mission i,
# predicting landing V_min at i+k for k in HORIZONS (multi-output + per-horizon mask).
# Output: raw (UNSCALED) tensors in sequence_dataset.npz + sequence_dataset_meta.json.
# Scaling is done per-fold on TRAIN cells in 12_sequence_models.py (no cross-cell leakage here).
import json
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
HORIZONS = [1, 10, 25, 50, 100]
W = 40

# dynamic per-mission features (one value per timestep). 'clean' added as a 0/1 channel.
DYN = ["land_vmin", "land_tmax", "land_ipk", "to_vmin", "to_tmax", "to_ipk",
       "q_mAh", "e_Wh", "cr_imean", "q_chg", "e_chg", "cc_dur", "cv_dur",
       "rest_dur", "v_pre_to", "t_pre_to", "chg_imax",
       "soh_lka", "R20_1s_lka", "R60_1s_lka", "age_days", "clean"]
# static per-cell protocol covariates (constant over the cell's life)
STATIC = ["amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale"]

LOG = BASE / "sequence_build.log"


def log(m):
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(str(m) + "\n")


def main():
    open(LOG, "w").close()
    log("start")
    src = BASE / "modeling_dataset_plus.parquet"
    if not src.exists():
        src = BASE / "modeling_dataset.parquet"
    D = pd.read_parquet(src).sort_values(["cell", "mission_idx"]).reset_index(drop=True)
    log(f"loaded {src.name} rows={len(D)}")

    # ensure lka cols exist (fallback to interpolated if plus file missing them)
    for a, b in [("soh_lka", "soh_pct"), ("R20_1s_lka", "R20_1s"), ("R60_1s_lka", "R60_1s")]:
        if a not in D.columns:
            D[a] = D[b]
            log(f"WARN {a} missing -> fell back to {b}")

    # targets + clean-at-target (recomputed here; self-contained)
    for k in HORIZONS:
        D[f"_y{k}"] = D.groupby("cell")["land_vmin"].shift(-k)
        D[f"_cln{k}"] = D.groupby("cell")["clean"].shift(-k).fillna(False).astype(bool)

    # NaN-fill dynamic numeric features with global median (mostly VAH26 R cols)
    fill = {}
    for c in DYN:
        if c == "clean":
            continue
        med = float(np.nanmedian(D[c].to_numpy(float)))
        fill[c] = med
        D[c] = D[c].fillna(med)
    log("nan-fill medians: " + json.dumps({k: round(v, 4) for k, v in fill.items()}))

    cells = sorted(D["cell"].unique())
    X_seq, X_static, Y, M, cell_out, midx_out = [], [], [], [], [], []
    per_h_valid = {k: 0 for k in HORIZONS}

    for cell in cells:
        sub = D[D["cell"] == cell].sort_values("mission_idx").reset_index(drop=True)
        n = len(sub)
        cols = []
        for c in DYN:
            if c == "clean":
                cols.append(sub["clean"].to_numpy(float))
            else:
                cols.append(sub[c].to_numpy(float))
        dyn = np.column_stack(cols).astype(np.float32)           # (n, F_dyn)
        cleanarr = sub["clean"].to_numpy(bool)
        stat = sub[STATIC].to_numpy(float)[0].astype(np.float32)  # constant per cell
        yk = {k: sub[f"_y{k}"].to_numpy(float) for k in HORIZONS}
        ck = {k: sub[f"_cln{k}"].to_numpy(bool) for k in HORIZONS}
        mid = sub["mission_idx"].to_numpy()

        made = 0
        for i in range(W - 1, n):
            if not cleanarr[i]:
                continue                       # anchor must be clean
            ys, ms, any_valid = [], [], False
            for k in HORIZONS:
                valid = (not np.isnan(yk[k][i])) and bool(ck[k][i])  # i+k exists, target clean
                ys.append(yk[k][i] if valid else 0.0)
                ms.append(1.0 if valid else 0.0)
                if valid:
                    any_valid = True
                    per_h_valid[k] += 1
            if not any_valid:
                continue
            X_seq.append(dyn[i - W + 1:i + 1])  # (W, F_dyn)
            X_static.append(stat)
            Y.append(ys)
            M.append(ms)
            cell_out.append(cell)
            midx_out.append(int(mid[i]))
            made += 1
        log(f"{cell}: missions={n} samples={made}")

    X_seq = np.asarray(X_seq, dtype=np.float32)
    X_static = np.asarray(X_static, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32)
    cell_arr = np.asarray(cell_out)
    midx_arr = np.asarray(midx_out, dtype=np.int32)

    np.savez_compressed(BASE / "sequence_dataset.npz",
                        X_seq=X_seq, X_static=X_static, Y=Y, M=M,
                        cell=cell_arr, mission_idx=midx_arr)

    meta = dict(
        W=W, horizons=HORIZONS, dyn_features=DYN, static_features=STATIC,
        n_samples=int(X_seq.shape[0]), n_dyn=len(DYN), n_static=len(STATIC),
        shape_X_seq=list(X_seq.shape), shape_X_static=list(X_static.shape),
        shape_Y=list(Y.shape), per_horizon_valid={str(k): per_h_valid[k] for k in HORIZONS},
        nan_fill=fill, target="land_vmin at i+k (mV via *1000 if desired); raw volts here",
        scaling="NONE - fit StandardScaler on TRAIN cells per LOCO fold in 12_sequence_models.py",
        notes="full windows only; anchor clean; per-horizon target-clean mask in M; "
              "split by 'cell' for LOCO; anchor mission = last timestep (mission_idx).")
    with open(BASE / "sequence_dataset_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    with open(BASE / "sequence_build_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("SEQUENCE BUILD SUMMARY\n\n")
        fh.write(f"X_seq   {X_seq.shape}  (samples, W, F_dyn)  dtype={X_seq.dtype}\n")
        fh.write(f"X_static{X_static.shape}\nY       {Y.shape}\nM       {M.shape}\n")
        fh.write(f"total samples: {X_seq.shape[0]}\n")
        fh.write("per-horizon valid targets: " + json.dumps(per_h_valid) + "\n")
        fh.write("(baseline n for reference: k1=20823 k10=20601 k25=20245 k50=19676 k100=18576)\n")
        sz = (BASE / "sequence_dataset.npz").stat().st_size / 1e6
        fh.write(f"npz size: {sz:.1f} MB\n")
        # quick leakage/shape sanity: target volts range
        fh.write(f"Y (where M=1) min/max: {float(Y[M>0].min()):.4f} / {float(Y[M>0].max()):.4f}\n")
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        with open(BASE / "sequence_build_ERROR.txt", "w", encoding="utf-8") as fh:
            fh.write(repr(e) + "\n\n" + traceback.format_exc())
        try:
            log("ERROR " + repr(e))
        except Exception:
            pass
        raise
