"""Step 1: read the exported sweeps and write data/spectra.npz.

Usage: python src/read_sweeps.py FOLDER

data/sweeps.csv lists one sweep per row, in the order of the output, with the columns
  file        path below FOLDER
  exp         COR, NPE, EPI or MIX
  run         name of the run
  code        C0-C5 for the six levels, or three letters H/L for a mixture
  droplet_id  the same text for all sweeps of one droplet
  time        time of the sweep (ISO format)
  extra       True for droplets measured outside the regular design
  screen_with run whose regular sweeps are the reference of the 10 Hz screen (normally the same as run)
Each sweep file is a CSV with the columns Frequency, Z and Deg. Numbers may carry k, M, m or u.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA

QUANTITIES = ("Z_ohm", "phase_deg", "Re_ohm", "Im_ohm", "G_S", "B_S", "log10_Z")
NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([kKMmu\u00b5\u03bc]?)\s*$")
SCALE = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3, "u": 1e-6, "\u00b5": 1e-6, "\u03bc": 1e-6}


def number(text):
    m = NUMBER.fullmatch(str(text))
    if m is None:
        raise ValueError(f"not a number: {text!r}")
    return float(m[1]) * SCALE[m[2]]


def quantities(z, deg):
    """The seven stored quantities from |Z| in ohm and the phase in degrees."""
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.stack((z, deg, z * c, z * s, c / z, -s / z, np.log10(z)))


def read_sweep(path):
    t = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    t.columns = [c.strip() for c in t.columns]
    if list(t.columns) != ["Frequency", "Z", "Deg"]:
        raise ValueError(f"unexpected columns in {path}")
    f, z, deg = np.array([[number(v) for v in t[c]] for c in t.columns])
    if np.any(np.diff(f) <= 0) or np.any(f <= 0) or np.any(z <= 0):
        raise ValueError(f"invalid frequency or impedance in {path}")
    return f, quantities(z, deg)


def main(folder):
    table = pd.read_csv(DATA / "sweeps.csv")
    grid, data = None, []
    for name in table.file:
        f, x = read_sweep(Path(folder) / name)
        if grid is None:
            grid = f
        elif not np.allclose(f, grid, rtol=1e-9):
            raise ValueError(f"other frequency grid in {name}")
        data.append(x)
    np.savez_compressed(DATA / "spectra.npz", frequency_hz=grid, scan_spectra=np.array(data), features=np.array(QUANTITIES))
    print(len(data), "sweeps,", len(grid), "frequencies")


if __name__ == "__main__":
    main(sys.argv[1])
