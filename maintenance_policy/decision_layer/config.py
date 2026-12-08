"""Path configuration for the decision-layer scripts (same convention as prognostics/config.py).

DATA_DIR : raw Bills et al. (2023) files (not needed by these scripts)
WORK_DIR : folder holding modeling_dataset.parquet, modeling_dataset_plus.parquet and seqmodel_preds.parquet,
           where the decision tables and figures are written (default: <repo>/results; override with THESIS_WORK_DIR)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("THESIS_DATA_DIR", REPO / "data" / "raw"))
WORK_DIR = Path(os.environ.get("THESIS_WORK_DIR", REPO / "results"))
for sub in ("", "figures"):
    (WORK_DIR / sub).mkdir(parents=True, exist_ok=True)
