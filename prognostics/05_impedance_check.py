# 05_impedance_check.py - validate & integrate VAHxx_impedance.csv with detected RPT events
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

DATA = DATA_DIR
BASE = WORK_DIR
CLEAN = BASE / "clean"

summ = pd.read_csv(BASE / "fleet_summary_clean.csv", index_col=0)
first_shown = False
rows, merged_all = [], []

for fp in sorted(DATA.glob("VAH*_impedance.csv")):
    cell = fp.stem.replace("_impedance", "")
    imp = pd.read_csv(fp)
    imp.columns = [str(c).strip() for c in imp.columns]
    if not first_shown:
        print(f"--- sample: {fp.name} ---")
        print(imp.head(4).to_string())
        print()
        first_shown = True
    cyc_col = next((c for c in imp.columns if "cycle" in c.lower()), None)
    rcols = [c for c in imp.columns if c != cyc_col and pd.api.types.is_numeric_dtype(imp[c])]
    n_cap = int(summ.loc[cell, "n_cap"]) if cell in summ.index else -1
    r0 = imp[rcols[0]] if rcols else pd.Series(dtype=float)
    rows.append(dict(
        cell=cell, imp_rows=len(imp), n_cap=n_cap, delta=len(imp) - n_cap,
        r_first=round(float(r0.iloc[0]), 4) if len(r0) else np.nan,
        r_last=round(float(r0.iloc[-1]), 4) if len(r0) else np.nan,
        growth_pct=round(100 * (float(r0.iloc[-1]) / float(r0.iloc[0]) - 1), 1)
        if len(r0) and float(r0.iloc[0]) != 0 else np.nan))
    ev = pd.read_csv(CLEAN / f"{cell}_events.csv")
    cap = ev[ev["type"] == "captest"].sort_values("t_start").reset_index(drop=True)
    k = min(len(cap), len(imp))
    m = cap.iloc[:k][["event_idx", "t_start", "q_mAh"]].copy()
    for c in rcols:
        m[c] = imp[c].iloc[:k].to_numpy()
    if cyc_col:
        m["raw_cycle_from_imp"] = imp[cyc_col].iloc[:k].to_numpy()
    m.insert(0, "cell", cell)
    m["n_mismatch"] = len(imp) - len(cap)
    merged_all.append(m)

rep = pd.DataFrame(rows).set_index("cell")
print("=== IMPEDANCE FILES vs DETECTED RPT EVENTS ===")
print(rep.to_string())
R = pd.concat(merged_all, ignore_index=True)
R.to_csv(CLEAN / "resistance_all.csv", index=False)
print(f"\nsaved {len(R)} matched RPT-resistance rows -> clean/resistance_all.csv")
print("IMPEDANCE DONE", flush=True)
