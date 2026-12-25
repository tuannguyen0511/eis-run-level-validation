"""Folders. Set EIS_DATA and EIS_RESULTS to use other places than ./data and ./results."""
import os
from pathlib import Path

DATA = Path(os.environ.get("EIS_DATA", "data"))
OUT = Path(os.environ.get("EIS_RESULTS", "results"))
OUT.mkdir(parents=True, exist_ok=True)

LEVELS = {  # cortisol in ng/mL, norepinephrine (NPE) and epinephrine (EPI) in pg/mL
    "COR": [0, 1, 5, 10, 50, 100],
    "NPE": [0, 1, 10, 30, 50, 100],
    "EPI": [0, 1, 10, 30, 50, 100],
}
MIXTURES = ["HLL", "LHL", "LLH", "HHL", "LHH", "HLH"]  # high/low in the order cortisol, NPE, EPI
