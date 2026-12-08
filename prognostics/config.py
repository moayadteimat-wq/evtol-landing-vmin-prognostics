"""Path configuration shared by all scripts.

DATA_DIR : folder holding the raw Bills et al. (2023) files VAHxx.csv and VAHxx_impedance.csv
           (default: <repo>/data/raw; override with the environment variable THESIS_DATA_DIR)
WORK_DIR : folder for all derived outputs - cache/, clean/, figures/ and result tables
           (default: <repo>/results; override with THESIS_WORK_DIR)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("THESIS_DATA_DIR", REPO / "data" / "raw"))
WORK_DIR = Path(os.environ.get("THESIS_WORK_DIR", REPO / "results"))
for sub in ("", "cache", "clean", "figures"):
    (WORK_DIR / sub).mkdir(parents=True, exist_ok=True)
