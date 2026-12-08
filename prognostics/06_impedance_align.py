# 06_impedance_align.py - align impedance rows to detected RPT events via cycle numbers
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, WORK_DIR

DATA = DATA_DIR
CLEAN = WORK_DIR / "clean"
REN = {"20%_1_second": "R20_1s", "20%_30_second": "R20_30s",
       "60%_1_second": "R60_1s", "60%_30_second": "R60_30s"}
RCOLS = ["R20_1s", "R20_30s", "R60_1s", "R60_30s"]

all_recs = []
for fp in sorted(DATA.glob("VAH*_impedance.csv")):
    cell = fp.stem.replace("_impedance", "")
    imp = pd.read_csv(fp)
    imp.columns = [str(c).strip() for c in imp.columns]
    cyc_col = next(c for c in imp.columns if "cycle" in c.lower())
    imp = imp.rename(columns=REN)
    ev = pd.read_csv(CLEAN / f"{cell}_events.csv").sort_values("t_start").reset_index(drop=True)
    ev["gidx1"] = np.arange(1, len(ev) + 1)
    cap = ev[ev["type"] == "captest"][["event_idx", "gidx1", "t_start", "q_mAh"]].reset_index(drop=True)
    used, diffs, nm_imp = set(), [], 0
    for j in range(len(imp)):
        cn = float(imp[cyc_col].iloc[j])
        d = (cap["gidx1"] - cn).abs().astype(float)
        for k in used:
            d.loc[k] = np.inf
        k = int(d.idxmin())
        if d.loc[k] <= 5:
            used.add(k)
            diffs.append(int(cap.loc[k, "gidx1"] - cn))
            rec = dict(cell=cell, event_idx=int(cap.loc[k, "event_idx"]),
                       gidx1=int(cap.loc[k, "gidx1"]), imp_cn=int(cn),
                       t_start=float(cap.loc[k, "t_start"]), q_mAh=float(cap.loc[k, "q_mAh"]))
            for c in RCOLS:
                if c in imp.columns:
                    rec[c] = float(imp[c].iloc[j])
            all_recs.append(rec)
        else:
            nm_imp += 1
    unm = [int(cap.loc[k, "gidx1"]) for k in range(len(cap)) if k not in used]
    mx = max(map(abs, diffs)) if diffs else 0
    print(f"{cell}: imp={len(imp)} caps={len(cap)} matched={len(used)} "
          f"imp_unmatched={nm_imp} maxdiff={mx} missing_RPT_at_cycle={unm}", flush=True)

R = pd.DataFrame(all_recs).sort_values(["cell", "gidx1"])
R.to_csv(CLEAN / "resistance_all.csv", index=False)
print(f"\nsaved {len(R)} aligned rows -> clean/resistance_all.csv")
print("ALIGN DONE", flush=True)
