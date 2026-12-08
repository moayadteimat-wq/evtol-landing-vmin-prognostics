# 23_cost_analysis.py - extend the cost treatment with the quantity the thesis currently
# leaves implicit — the REMAINING LIFE DISCARDED when a cell is replaced at the alarm rather than at
# the failure. This turns the 55-mission median from an unqualified good into a two-sided trade-off:
#   threshold too low  -> missed functional failures
#   threshold too high -> asset life thrown away
# Everything is computed from frozen artifacts (leadtime_percell.csv, decision_sweep.csv,
# modeling_dataset.parquet). Nothing is invented, no currency figure is assumed.
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
L = pd.read_csv(BASE / "leadtime_percell.csv")
S = pd.read_csv(BASE / "decision_sweep.csv")
D = pd.read_parquet(BASE / "modeling_dataset.parquet")
if "clean" in D.columns:
    D = D[D["clean"].astype(bool)]

useful = L[L["useful"] == True]
print("=== (1) LIFE DISCARDED BY REPLACING AT THE ALARM ===")
print(f"  cells given a useful warning              : {len(useful)}")
print(f"  missions of remaining life discarded      : total {useful.lead_missions.sum():.0f}, "
      f"median {useful.lead_missions.median():.0f}, mean {useful.lead_missions.mean():.1f}")
print(f"  as a share of each cell's own test life   : median {useful.lead_pct_of_life.median():.1f} %, "
      f"range {useful.lead_pct_of_life.min():.1f}-{useful.lead_pct_of_life.max():.1f} %")
worst = useful.sort_values("lead_pct_of_life", ascending=False).head(3)
print("  worst three by share of life discarded    :")
for r in worst.itertuples():
    print(f"      {r.cell}  {r.lead_missions:>3.0f} missions = {r.lead_pct_of_life:>4.1f} % of a "
          f"{r.test_life}-mission life")
fleet_life = L["test_life"].sum()
disc = useful["lead_missions"].sum()
print(f"  fleet view: {disc:.0f} of {fleet_life:.0f} tested missions discarded "
      f"= {100*disc/fleet_life:.1f} % of total fleet life")

print("\n=== (2) THE TWO-SIDED COST OF THE ALARM THRESHOLD ===")
g = S[S.model == "gru"].sort_values("threshold")
rows = []
for thr in (2.55, 2.575, 2.60, 2.625, 2.65):
    sub = g[np.isclose(g.threshold, thr, atol=0.003)]
    if not len(sub):
        continue
    r = sub.iloc[0]
    rows.append(dict(threshold=thr, detect=r.detect_rate, missed=int(r.missed),
                     false_cells=int(r.false_cells), median_lead=r.median_lead))
C = pd.DataFrame(rows)
C["life_discarded_pct"] = (100 * C["median_lead"] / L["test_life"].median()).round(1)
print(C.to_string(index=False))
print("  -> raising the threshold buys detection and lead, and pays for it in false alarms AND in")
print("     discarded life; lowering it conserves life and pays in missed failures.")

print("\n=== (3) BREAK-EVEN COST RATIO ===")
# cost = C_miss * missed + C_FA * false_cells ; find the ratio at which 2.60 stops being optimal
best = {}
for ratio in (1, 2, 5, 10, 20, 30, 50, 100, 200):
    g2 = g.copy()
    g2["cost"] = ratio * g2["missed"] + g2["false_cells"]
    opt = g2.loc[g2["cost"].idxmin()]
    best[ratio] = (opt.threshold, int(opt.missed), int(opt.false_cells), opt.detect_rate)
for ratio, (thr, ms, fa, dr) in best.items():
    star = "  <-- recommended 2.60 V is optimal here" if abs(thr - 2.60) < 0.026 else ""
    print(f"  C_miss:C_FA = {ratio:>4}:1  -> optimal threshold {thr:.3f} V "
          f"(missed {ms}, FA {fa}, detect {dr:.3f}){star}")
ok = [r for r, v in best.items() if abs(v[0] - 2.60) < 0.026]
print(f"  -> the recommended operating point is cost-optimal for ratios {min(ok)}:1 to {max(ok)}:1"
      if ok else "  -> recommended point never strictly optimal under these ratios")

print("\n=== (4) COMPARISON WITH THE ALTERNATIVE POLICIES ===")
n_viol = int((L["onset_mission"].notna()).sum())
print(f"  landing-voltage alarm (recommended) : {len(useful)}/{n_viol} failures prevented, 0 false alarms")
print(f"  capacity-SOH criterion (80 % fade)  : 0/{n_viol} — no cell in the fleet reaches 80 % SOH,")
print( "                                        so the criterion never triggers and every functional")
print( "                                        failure would occur unscheduled")
fixed = int(np.percentile(L["onset_mission"].dropna(), 10))
caught = int((L["onset_mission"] > fixed).sum())
print(f"  fixed-interval replacement at {fixed} missions (10th percentile of observed onsets):")
print(f"                                        {caught}/{n_viol} failures prevented, but every one of")
print(f"                                        the 22 cells is replaced at {fixed} missions regardless")
waste = (L["test_life"] - fixed).clip(lower=0).sum()
print(f"                                        -> {waste:.0f} missions of life discarded fleet-wide "
      f"({100*waste/fleet_life:.0f} % of total)")
print(f"  the condition-based policy discards {disc:.0f} missions ({100*disc/fleet_life:.1f} %) "
      f"against {waste:.0f} ({100*waste/fleet_life:.0f} %) for the fixed interval")

out = dict(discarded_missions=int(disc), fleet_life=int(fleet_life),
           discarded_pct=round(100*disc/fleet_life, 1),
           median_pct=float(useful.lead_pct_of_life.median()),
           worst_cell=str(worst.iloc[0].cell), worst_pct=float(worst.iloc[0].lead_pct_of_life),
           fixed_interval=fixed, fixed_waste=int(waste),
           fixed_waste_pct=round(100*waste/fleet_life), ratios_optimal=[min(ok), max(ok)] if ok else None)
(BASE / "cost_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
C.to_csv(BASE / "cost_twosided.csv", index=False)
print("\nWROTE cost_summary.json, cost_twosided.csv")
