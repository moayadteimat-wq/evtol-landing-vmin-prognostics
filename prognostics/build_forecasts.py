# build_forecasts.py - assemble forecasts/forecasts.csv (+ .parquet): one row per (cell, anchor mission, horizon k)
# with the LOCO forecasts of landing Vmin (GRU seed 0 and last-known-anchor XGBoost), the observed value,
# split-conformal half-widths per horizon, the state at the anchor mission, protocol covariates and the
# functional end-of-life mission. This file is the interface between the prognostic models and the
# maintenance-decision experiments. Reads results/seqmodel_preds.parquet, results/conformal_summary.csv,
# results/modeling_dataset.parquet and results/protocol_groups.csv.
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FC = ROOT / "results", ROOT / "forecasts"
FC.mkdir(exist_ok=True)
V_TH = 2.55

P = pd.read_parquet(RES / "seqmodel_preds.parquet")
P = P[P.model.isin(["gru", "xgb_lka"])].copy()
P["model"] = P["model"].map({"gru": "gru", "xgb_lka": "xgb"})
W = P.pivot_table(index=["cell", "mission_idx", "k"], columns="model", values=["y_true", "y_pred"]).reset_index()
W.columns = ["cell", "mission_idx", "k"] + [f"{a}_{b}" for a, b in W.columns[3:]]
W = W.rename(columns={"y_true_gru": "y_true"}).drop(columns=[c for c in W.columns if c == "y_true_xgb"])
W["target_mission"] = W["mission_idx"] + W["k"]

# conformal half-widths per horizon (split-conformal, LOCO calibration)
C = pd.read_csv(RES / "conformal_summary.csv")
for lvl, tag in [(0.8, "80"), (0.9, "90"), (0.95, "95")]:
    hw = C[np.isclose(C.level_nominal, lvl)].set_index("k")["MPIW_mV"] / 2.0 / 1000.0
    W[f"halfwidth{tag}_V"] = W["k"].map(hw)

# protocol covariates and observed state at the anchor mission
D = pd.read_parquet(RES / "modeling_dataset.parquet")
D = D[D["clean"] == 1] if "clean" in D else D
S = D[["cell", "mission_idx", "land_vmin", "soh_pct", "amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale"]]
W = W.merge(S, on=["cell", "mission_idx"], how="left")
G = pd.read_csv(RES / "protocol_groups.csv")
W["group"] = W["cell"].map(dict(zip(G.cell, G.group)))

# functional end of life per cell: first clean mission with landing Vmin <= V_TH
eol = D[D.land_vmin <= V_TH].groupby("cell").mission_idx.min()
W["eol_mission"] = W["cell"].map(eol)
W["reaches_eol"] = W["eol_mission"].notna().astype(int)
W = W.sort_values(["cell", "mission_idx", "k"]).reset_index(drop=True)
W.to_csv(FC / "forecasts.csv", index=False)
W.to_parquet(FC / "forecasts.parquet", index=False)
json.dump({
    "source": "prognostics/12_sequence_models.py output (results/seqmodel_preds.parquet): GRU seed 0 and last-known-anchor XGBoost, LOCO",
    "y_pred_gru / y_pred_xgb": "forecast of landing Vmin (V) for mission mission_idx + k, made at mission_idx",
    "y_true": "observed landing Vmin (V) at target_mission",
    "halfwidthNN_V": "split-conformal prediction-interval half-width at nominal coverage NN %, per horizon, LOCO calibration (conformal_summary.csv MPIW/2)",
    "land_vmin / soh_pct": "observed state at the anchor mission (available to a maintenance policy)",
    "eol_mission": "first clean mission with land_vmin <= 2.55 V (functional failure); NaN = never reached",
    "note": "Frozen input of the maintenance-decision experiments (Paper B). Regenerating it reproduces the file exactly from the files above.",
}, open(FC / "forecasts_README.json", "w", encoding="utf-8"), indent=2)
print(f"forecasts.csv: {len(W)} rows, cells={W.cell.nunique()}, horizons={sorted(int(k) for k in W.k.unique())}")
