# 08_fleet_table.py - assemble the fleet description table for Ch3 (grounded in the data).
import pandas as pd
import numpy as np
from pathlib import Path
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
PROTO = {  # from Bills et al. 2023 Table 2
    "VAH01": "Baseline", "VAH02": "Cruise 1000 s", "VAH05": "Power −10%", "VAH06": "Charge C/2",
    "VAH07": "EOC 4.0 V", "VAH09": "Ambient 20 °C", "VAH10": "Ambient 30 °C", "VAH11": "Power −20%",
    "VAH12": "Cruise 400 s", "VAH13": "Cruise 600 s", "VAH15": "Cruise 1000 s", "VAH16": "Charge 1.5C",
    "VAH17": "Baseline", "VAH20": "Charge 1.5C", "VAH22": "Cruise 1000 s", "VAH23": "EOC 4.1 V",
    "VAH24": "Charge C/2", "VAH25": "Ambient 20 °C", "VAH26": "Cruise 600 s", "VAH27": "Baseline",
    "VAH28": "Power −10%", "VAH30": "Ambient 35 °C",
}
BROKEN = {"VAH05", "VAH06", "VAH07", "VAH09", "VAH22"}

D = pd.read_parquet(BASE / "modeling_dataset_plus.parquet")
print("modeling_dataset_plus columns (", len(D.columns), "):")
print(list(D.columns))
soh_col = "soh_lka" if "soh_lka" in D.columns else ("soh_pct" if "soh_pct" in D.columns else None)

Dc = D[D["clean"] & D["land_vmin"].notna()].sort_values(["cell", "mission_idx"])
rows = []
for c in sorted(D["cell"].unique()):
    s = Dc[Dc.cell == c]
    n = len(s)
    soh_final = round(float(s[soh_col].dropna().iloc[-1]), 1) if soh_col and s[soh_col].notna().any() else np.nan
    viol = s[s.land_vmin <= 2.55]
    eol = int(viol.mission_idx.min()) if len(viol) else None
    vmin_final = round(float(s.land_vmin.iloc[-1]), 3)
    rows.append(dict(cell=c, protocol=PROTO.get(c, "?"), n_missions=n,
                     final_SOH_pct=soh_final, final_land_vmin=vmin_final,
                     functional_EOL=eol if eol is not None else "—",
                     recut="yes" if c in BROKEN else ""))
F = pd.DataFrame(rows)
F.to_csv(BASE / "fleet_table_ch3.csv", index=False)
print("\n=== FLEET TABLE (Ch3) ===")
print(F.to_string(index=False))
print(f"\nTotals: {len(F)} cells, {F.n_missions.sum()} clean missions, "
      f"{(F.functional_EOL != '—').sum()} cells reach functional EOL (<=2.55V).")
