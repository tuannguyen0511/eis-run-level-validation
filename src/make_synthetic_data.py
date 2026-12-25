"""Synthetic data with the layout of the measured data, so that every script can be run.

Usage: python src/make_synthetic_data.py [CHANGE]
Writes data/spectra.npz and data/sweeps.csv. The circuit values and the noise are invented round numbers, not values from
the measurements. CHANGE (default 0.05) is the relative change of Q at the highest level of COR; NPE and EPI have none.
"""
import sys

import numpy as np
import pandas as pd

from config import DATA, LEVELS, MIXTURES
from read_sweeps import QUANTITIES, quantities

RUNS = {"COR": 5, "NPE": 3, "EPI": 4, "MIX": 4}


def main(change):
    g = np.random.default_rng(1)
    f = np.geomspace(10, 50e6, 1000)
    w, lf = 2j * np.pi * f, np.log10(f)
    # smooth random curves: independent values at 25 knots, joined by straight lines
    knots = np.linspace(lf[0], lf[-1], 25)
    curve = lambda sd: sd * np.interp(lf, knots, g.standard_normal(25))
    x, rows, clock = [], [], pd.Timestamp("2000-01-01 09:00")
    for e, runs in RUNS.items():
        for r in range(runs):
            run = g.normal(0, [0.02, 0.02, 0.004, 0.02])
            for l in range(6):
                drop = run + g.normal(0, [0.005, 0.005, 0.001, 0.005])
                bump = curve(0.001), curve(0.05)
                c = LEVELS[e][l] / 100 if e in LEVELS else 0
                code = f"C{l}" if e in LEVELS else MIXTURES[l]
                for k in range(5):
                    R0, Q, n, C1 = 100 * 10 ** drop[0], 1e-6 * 10 ** (drop[1] + 0.002 * k), 0.88 + drop[2], 2e-11 * 10 ** drop[3]
                    Q *= 1 + change * c * (e == "COR")
                    z = w * 1e-7 + 1 / (1 / (R0 + 1 / (Q * w ** n)) + w * C1)
                    mag = abs(z) * 10 ** (bump[0] + g.normal(0, 1e-5, len(f)))
                    x.append(quantities(mag, np.degrees(np.angle(z)) + bump[1] + g.normal(0, 1e-3, len(f))))
                    clock += pd.Timedelta(minutes=5)
                    rows.append(dict(file="", exp=e, run=f"R{r + 1}", code=code, droplet_id=f"{e}-R{r + 1}-{l}-{code}",
                                     time=clock, extra=False, screen_with=f"R{r + 1}"))
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "spectra.npz").exists():
        raise SystemExit(f"{DATA / 'spectra.npz'} exists already; delete it or set EIS_DATA to another folder")
    np.savez_compressed(DATA / "spectra.npz", frequency_hz=f, scan_spectra=np.array(x), features=np.array(QUANTITIES))
    pd.DataFrame(rows).to_csv(DATA / "sweeps.csv", index=False)
    print(len(x), "sweeps of", len(x) // 5, "droplets")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.05)
