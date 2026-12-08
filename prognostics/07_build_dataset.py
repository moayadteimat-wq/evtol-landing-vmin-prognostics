# 07_build_dataset.py - unified per-mission modeling dataset
# One row per mission: mission response + preceding-charge features +
# interpolated health anchors (capacity SOH, DC resistance) + protocol covariates.
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

DATA = DATA_DIR
BASE = WORK_DIR
CACHE, CLEAN = BASE / "cache", BASE / "clean"

COVS = {  # cell: (amb_C, chg_C, eoc_V, cruise_s_nom, p_scale)
    "VAH01": (25, 1.0, 4.2, 800, 1.0), "VAH17": (25, 1.0, 4.2, 800, 1.0), "VAH27": (25, 1.0, 4.2, 800, 1.0),
    "VAH02": (25, 1.0, 4.2, 1000, 1.0), "VAH15": (25, 1.0, 4.2, 1000, 1.0), "VAH22": (25, 1.0, 4.2, 1000, 1.0),
    "VAH12": (25, 1.0, 4.2, 400, 1.0), "VAH13": (25, 1.0, 4.2, 600, 1.0), "VAH26": (25, 1.0, 4.2, 600, 1.0),
    "VAH05": (25, 1.0, 4.2, 800, 0.9), "VAH28": (25, 1.0, 4.2, 800, 0.9), "VAH11": (25, 1.0, 4.2, 800, 0.8),
    "VAH06": (25, 0.5, 4.2, 800, 1.0), "VAH24": (25, 0.5, 4.2, 800, 1.0),
    "VAH16": (25, 1.5, 4.2, 800, 1.0), "VAH20": (25, 1.5, 4.2, 800, 1.0),
    "VAH07": (25, 1.0, 4.0, 800, 1.0), "VAH23": (25, 1.0, 4.1, 800, 1.0),
    "VAH09": (20, 1.0, 4.2, 800, 1.0), "VAH25": (20, 1.0, 4.2, 800, 1.0),
    "VAH10": (30, 1.0, 4.2, 800, 1.0), "VAH30": (35, 1.0, 4.2, 800, 1.0),
}
RCOLS = ["R20_1s", "R20_30s", "R60_1s", "R60_30s"]

RES = pd.read_csv(CLEAN / "resistance_all.csv")
out = []
for fp in sorted(CLEAN.glob("VAH*_events.csv")):
    cell = fp.stem.replace("_events", "")
    ev = pd.read_csv(fp).sort_values("t_start").reset_index(drop=True)
    ev["gidx1"] = np.arange(1, len(ev) + 1)
    ev["prev_end"] = ev["t_end"].shift(1)
    raw = pd.read_parquet(CACHE / f"{cell}.parquet")
    raw = raw[~raw["time_s"].duplicated(keep="first")].reset_index(drop=True)
    raw["Ecell_V"] = raw["Ecell_V"].where(raw["Ecell_V"] <= 4.4).interpolate(limit_direction="both")
    t = raw["time_s"].to_numpy(float)
    I = raw["I_mA"].to_numpy(float) / 1000.0
    V = raw["Ecell_V"].to_numpy(float)
    T = raw["Temperature__C"].to_numpy(float)

    cap = ev[ev["type"] == "captest"].copy()
    if len(cap):
        ix = np.clip(np.searchsorted(t, cap["t_start"].to_numpy()), 0, len(t) - 1)
        cap["v_start"] = V[ix]
    anch = cap[cap["v_start"] >= 4.15] if len(cap) else cap
    if len(anch) < 2:
        anch = cap
    rs = RES[RES["cell"] == cell].sort_values("gidx1")

    mis = ev[ev["type"] == "mission"].reset_index(drop=True)
    mis["mission_idx"] = np.arange(len(mis))
    amb, chgC, eocV, crS, ps = COVS[cell]
    base_i = len(out)
    for r in mis.itertuples():
        a = np.searchsorted(t, r.prev_end if r.prev_end == r.prev_end else t[0])
        b = np.searchsorted(t, r.t_start)
        rec = dict(cell=cell, mission_idx=int(r.mission_idx), event_idx=int(r.event_idx),
                   gidx1=int(r.gidx1), t_start=float(r.t_start), age_days=float(r.t_start) / 86400.0,
                   amb_C=amb, chg_C=chgC, eoc_V=eocV, cruise_s_nom=crS, p_scale=ps,
                   q_mAh=r.q_mAh, e_Wh=r.e_Wh,
                   to_dur=r.to_dur, to_ipk=r.to_ipk, to_vmin=r.to_vmin, to_tmax=r.to_tmax,
                   cr_dur=getattr(r, "cr_dur", np.nan), cr_imean=getattr(r, "cr_imean", np.nan),
                   land_dur=getattr(r, "land_dur", np.nan), land_ipk=getattr(r, "land_ipk", np.nan),
                   land_vmin=getattr(r, "land_vmin", np.nan), land_tmax=getattr(r, "land_tmax", np.nan),
                   clean=bool((r.n_hi == 2) and (not r.gap_flag)))
        if b > a + 2:
            tw, Iw, Vw, Tw = t[a:b], I[a:b], V[a:b], T[a:b]
            pos = Iw > 0.05
            rec["q_chg"] = float(np.trapezoid(np.where(pos, Iw, 0.0), tw) / 3.6)
            rec["e_chg"] = float(np.trapezoid(np.where(pos, Iw * Vw, 0.0), tw) / 3600.0)
            imax = float(Iw.max())
            rec["chg_imax"] = imax
            if imax > 0.1:
                cc = Iw > 0.95 * imax
                rec["cc_dur"] = float(np.trapezoid(cc.astype(float), tw))
                rec["cv_dur"] = float(np.trapezoid(((Iw > 0.05) & ~cc).astype(float), tw))
            pix = np.where(pos)[0]
            last_chg = int(pix[-1]) if len(pix) else 0
            rec["rest_dur"] = float(tw[-1] - tw[last_chg])
            rec["v_pre_to"] = float(Vw[-1])
            rec["t_pre_to"] = float(Tw[-1])
            dtw = np.diff(tw)
            rec["chg_gap"] = bool(dtw.max() > 3600) if len(dtw) else False
        out.append(rec)

    gi = mis["gidx1"].to_numpy(float)
    if len(anch) >= 2:
        x = anch["gidx1"].to_numpy(float)
        y = anch["q_mAh"].to_numpy(float)
        soh = np.interp(gi, x, y) / y[0] * 100.0
        ext = (gi < x.min()) | (gi > x.max())
        for k in range(len(mis)):
            out[base_i + k]["soh_pct"] = float(soh[k])
            out[base_i + k]["soh_extrap"] = bool(ext[k])
    if len(rs) >= 2:
        x = rs["gidx1"].to_numpy(float)
        ext = (gi < x.min()) | (gi > x.max())
        for col in RCOLS:
            if col in rs.columns:
                vals = np.interp(gi, x, rs[col].to_numpy(float))
                for k in range(len(mis)):
                    out[base_i + k][col] = float(vals[k])
        for k in range(len(mis)):
            out[base_i + k]["r_extrap"] = bool(ext[k])
    print(f"{cell}: missions={len(mis)} soh_anchors={len(anch)}/{len(cap)} res_rows={len(rs)}", flush=True)
    del raw
    gc.collect()

D = pd.DataFrame(out)
for c in ["soh_extrap", "r_extrap", "chg_gap"]:
    D[c] = D[c].fillna(False).astype(bool)
D["viol"] = D["land_vmin"] <= 2.55
D.to_parquet(BASE / "modeling_dataset.parquet")
D.to_csv(BASE / "modeling_dataset.csv", index=False)
print(f"\nrows={len(D)}  cols={D.shape[1]}  clean={int(D['clean'].sum())}")
c = D[D["clean"] & D["land_vmin"].notna()]
print("corr(land_vmin, soh_pct):", round(float(c["land_vmin"].corr(c["soh_pct"])), 3))
print("corr(land_vmin, R20_1s):", round(float(c["land_vmin"].corr(c["R20_1s"])), 3))
print("corr(land_vmin, v_pre_to):", round(float(c["land_vmin"].corr(c["v_pre_to"])), 3))
print("\nNaN summary (top 8):")
print(D.isna().sum().sort_values(ascending=False).head(8).to_string())
print("DATASET DONE", flush=True)
