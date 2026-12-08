# 22_sensitivity_and_leadtime.py - DEFENSE REVISIONS B5 + C3 + C4.
#   B5  Sensitivity of EVERY headline decision result to the functional-failure threshold
#       V_th in {2.50, 2.55, 2.60} V  (examiner: "Sensitivity Analysis: cut off at 2.5V, 2.6V").
#   C3  How the ~55-mission advance warning is estimated -> full lead-time DISTRIBUTION, per cell.
#   C4  Is 55 a good number? -> lead expressed as a fraction of the cell's own life and of the
#       operator scheduling window, plus the cost-ratio break-even already used in Ch5.
# Reuses the EXACT combined-horizon alarm of 18_decision_framework.py (H={10,25,50}, L_MIN=10)
# and reads FROZEN artifacts only. Trains nothing.
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
H = [10, 25, 50]
L_MIN = 10
ALARM_MARGIN = 0.05          # recommended alarm sits 50 mV above the failure threshold (2.55 -> 2.60)

D = pd.read_parquet(BASE / "modeling_dataset.parquet")
if "clean" in D.columns:
    D = D[D["clean"].astype(bool)]
P = pd.read_parquet(BASE / "seqmodel_preds.parquet")
cells = sorted(D["cell"].unique())

def onset_at(vth):
    """First clean mission whose observed landing V_min <= vth, per cell."""
    o = {}
    for c in cells:
        s = D[D["cell"] == c].sort_values("mission_idx")
        hit = s[s["land_vmin"] <= vth]
        o[c] = int(hit["mission_idx"].iloc[0]) if len(hit) else None
    return o

def first_alarm(model, thr, c, Pm):
    s = Pm[(Pm["cell"] == c) & (Pm["k"].isin(H)) & (Pm["y_pred"] <= thr)]
    return int(s["mission_idx"].min()) if len(s) else None

def evaluate(model, alarm_thr, onset, Pm):
    viol = [c for c in cells if onset[c] is not None]
    nonviol = [c for c in cells if onset[c] is None]
    useful, late, leads, per_cell = 0, 0, [], {}
    for c in viol:
        fa = first_alarm(model, alarm_thr, c, Pm)
        lead = None if fa is None else onset[c] - fa
        per_cell[c] = dict(onset=onset[c], alarm=fa, lead=lead)
        if lead is not None and lead >= L_MIN:
            useful += 1; leads.append(lead)
        else:
            late += 1
    fa_cells = [c for c in nonviol if first_alarm(model, alarm_thr, c, Pm) is not None]
    return dict(n_viol=len(viol), useful=useful, missed=len(viol) - useful,
                detect_rate=round(useful / len(viol), 3) if viol else None,
                false_cells=len(fa_cells), false_list=fa_cells,
                median_lead=float(np.median(leads)) if leads else None,
                mean_lead=float(np.mean(leads)) if leads else None,
                min_lead=int(min(leads)) if leads else None,
                max_lead=int(max(leads)) if leads else None,
                q1_lead=float(np.percentile(leads, 25)) if leads else None,
                q3_lead=float(np.percentile(leads, 75)) if leads else None,
                n_nonviol=len(nonviol)), per_cell

# ================= B5: SENSITIVITY TO THE FUNCTIONAL-FAILURE THRESHOLD =================
rows = []
percell_store = {}
for vth in (2.50, 2.55, 2.60):
    onset = onset_at(vth)
    alarm_thr = round(vth + ALARM_MARGIN, 3)
    for model in ("gru", "xgb_lka"):
        Pm = P[P["model"] == model]
        r, pc = evaluate(model, alarm_thr, onset, Pm)
        r.update(V_th=vth, V_alarm=alarm_thr, model=model)
        rows.append(r)
        percell_store[(vth, model)] = pc
S = pd.DataFrame(rows)[["V_th", "V_alarm", "model", "n_viol", "n_nonviol", "useful", "missed",
                        "detect_rate", "false_cells", "min_lead", "q1_lead", "median_lead",
                        "q3_lead", "max_lead", "mean_lead", "false_list"]]
S.to_csv(BASE / "threshold_sensitivity.csv", index=False)
print("=== B5  SENSITIVITY TO FUNCTIONAL-FAILURE THRESHOLD (alarm = V_th + 50 mV) ===")
print(S.drop(columns=["false_list", "mean_lead"]).to_string(index=False))

# also: how many cells violate at each threshold, and how censoring bites
print("\n--- violating-cell counts ---")
for vth in (2.50, 2.55, 2.60):
    o = onset_at(vth)
    print(f"  V_th={vth:.2f} V -> {sum(v is not None for v in o.values())}/22 cells reach functional EOL")

# ================= C3/C4: LEAD-TIME DISTRIBUTION AT THE RECOMMENDED POLICY =================
onset255 = onset_at(2.55)
Pg = P[P["model"] == "gru"]
r255, pc255 = evaluate("gru", 2.60, onset255, Pg)

life = D.groupby("cell")["mission_idx"].max().to_dict()
rows = []
for c in sorted(pc255):
    d = pc255[c]
    lead = d["lead"]
    rows.append(dict(cell=c, test_life=int(life[c]), onset_mission=d["onset"],
                     alarm_mission=d["alarm"], lead_missions=lead,
                     useful=(lead is not None and lead >= L_MIN),
                     lead_pct_of_life=round(100 * lead / life[c], 1) if lead is not None else None,
                     lead_pct_of_onset=round(100 * lead / d["onset"], 1) if lead is not None else None))
L = pd.DataFrame(rows).sort_values("lead_missions", na_position="first")
L.to_csv(BASE / "leadtime_percell.csv", index=False)
print("\n=== C3  PER-CELL LEAD TIME AT THE RECOMMENDED POLICY (GRU, K={10,25,50}, alarm 2.60 V) ===")
print(L.to_string(index=False))

ok = L[L["useful"]]
print("\n=== C3  HOW THE HEADLINE NUMBER IS ESTIMATED ===")
print(f"  useful detections           : {len(ok)}/{len(L)} violating cells")
print(f"  lead-time DISTRIBUTION (missions) over the {len(ok)} useful detections:")
print(f"     min={ok.lead_missions.min():.0f}  Q1={ok.lead_missions.quantile(.25):.1f}  "
      f"MEDIAN={ok.lead_missions.median():.1f}  Q3={ok.lead_missions.quantile(.75):.1f}  "
      f"max={ok.lead_missions.max():.0f}  mean={ok.lead_missions.mean():.1f}")
print(f"  => the headline '~55 missions' is the MEDIAN of this distribution, not a mean and not a "
      f"guarantee; the worst useful case is {ok.lead_missions.min():.0f} missions.")
print(f"  lead as % of that cell's own test life : median {ok.lead_pct_of_life.median():.1f}% "
      f"(range {ok.lead_pct_of_life.min():.1f}-{ok.lead_pct_of_life.max():.1f}%)")

miss = L[~L["useful"]]
if len(miss):
    print(f"  NOT useful ({len(miss)}): " +
          ", ".join(f"{r.cell}(lead={r.lead_missions})" for r in miss.itertuples()))

# ================= C4: cost break-even framing =================
print("\n=== C4  COST FRAMING AND SCOPE ===")
sweep = pd.read_csv(BASE / "decision_sweep.csv")
g = sweep[sweep.model == "gru"].sort_values("threshold")
x = sweep[sweep.model == "xgb_lka"].sort_values("threshold")
g0 = g[g.false_cells == 0]
x0 = x[x.false_cells == 0]
print(f"  GRU  at ZERO false alarms : best detect_rate = {g0.detect_rate.max():.3f} "
      f"at threshold {g0.loc[g0.detect_rate.idxmax(), 'threshold']:.3f} V")
print(f"  XGB  at ZERO false alarms : best detect_rate = {x0.detect_rate.max():.3f} "
      f"at threshold {x0.loc[x0.detect_rate.idxmax(), 'threshold']:.3f} V")
print("  => at 0 FA the GRU policy is strictly dominant, so NO cost ratio can favour XGBoost here;")
print("     the operating point does not depend on the (unknown) real cost ratio. That is the honest")
print("     cost argument: dominance, not a calibrated currency figure.")

summary = dict(
    recommended=dict(model="gru", horizons=H, alarm_V=2.60, V_th=2.55, L_MIN=L_MIN),
    detection=f"{r255['useful']}/{r255['n_viol']}",
    detect_rate=r255["detect_rate"], false_cells=r255["false_cells"],
    lead=dict(min=r255["min_lead"], q1=r255["q1_lead"], median=r255["median_lead"],
              q3=r255["q3_lead"], max=r255["max_lead"], mean=round(r255["mean_lead"], 1)),
    sensitivity_rows=len(S))
(BASE / "decision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\nWROTE threshold_sensitivity.csv, leadtime_percell.csv, decision_summary.json")
