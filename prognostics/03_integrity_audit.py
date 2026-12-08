# 03_integrity_audit.py - row-level integrity audit of all 22 cached cells
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

CACHE = WORK_DIR / "cache"
OUT = CACHE.parent
rows = []
for fp in sorted(CACHE.glob("VAH*.parquet")):
    cell = fp.stem
    df = pd.read_parquet(fp)
    nan_cols = df.isna().sum()
    nan_cols = nan_cols[nan_cols > 0]
    dt = df["time_s"].diff()
    rows.append(dict(
        cell=cell,
        rows=len(df),
        nans=int(df.isna().sum().sum()),
        nan_cols=";".join(f"{k}:{v}" for k, v in nan_cols.items()) or "-",
        v_min=round(df["Ecell_V"].min(), 3),
        v_max=round(df["Ecell_V"].max(), 3),
        v_bad=int(((df["Ecell_V"] < 2.0) | (df["Ecell_V"] > 4.4)).sum()),
        t_min=round(df["Temperature__C"].min(), 1),
        t_max=round(df["Temperature__C"].max(), 1),
        t_bad=int(((df["Temperature__C"] < 5) | (df["Temperature__C"] > 80)).sum()),
        i_min_A=round(df["I_mA"].min() / 1000, 2),
        i_max_A=round(df["I_mA"].max() / 1000, 2),
        dt_med=round(float(dt.median()), 2),
        dt_max_h=round(float(dt.max()) / 3600, 2),
        gaps_1h=int((dt > 3600).sum()),
        dup_t=int((dt == 0).sum()),
        neg_t=int((dt < 0).sum()),
    ))
    print(f"{cell} audited", flush=True)
    del df
    gc.collect()

aud = pd.DataFrame(rows).set_index("cell")
aud.to_csv(OUT / "integrity_audit.csv")
print("\n=== INTEGRITY AUDIT ===")
print(aud.to_string())
print("\nAUDIT DONE", flush=True)
