"""Two-frequency ratio calibrations with fixed ratios: fits in sample and prediction of held-out runs.

Usage: python src/ratio_calibration.py
In sample: all sweeps, sweeps that passed quality control, and three of five sweeps per run and level (the three whose
mean is closest to the mean over runs; this choice uses the concentration label). LOD = 3.3 SD(intercepts of runs)/slope.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import DATA, LEVELS, OUT

# quantity and frequency (Hz) of numerator and denominator; levels used in the fit
RATIOS = {
    "COR": (("Z_ohm", 8.92e3), ("Im_ohm", 11.25e3), [1, 2, 3, 4, 5]),
    "NPE": (("Re_ohm", 2.03e3), ("Re_ohm", 2.22e3), [0, 2, 3, 4, 5]),
    "EPI": (("Re_ohm", 15.23e6), ("Im_ohm", 589.0), [0, 1, 2, 3, 4]),
}


def trim(v, rounds=4):
    """v: runs x sweeps. Mean of the three sweeps closest to the mean over runs."""
    sets = [list(s) for s in itertools.combinations(range(v.shape[1]), 3)]
    c = v.mean()
    for _ in range(rounds):
        k = [min(sets, key=lambda s: abs(e[s].mean() - c)) for e in v]
        c = np.mean([e[s].mean() for e, s in zip(v, k)])
    return np.array([e[s].mean() for e, s in zip(v, k)])


def calibrate(m, x, fit):
    """m: runs x levels. Slope, R2 of the level means and LOD."""
    x = np.asarray(x, float)
    y = m.mean(0)
    slope = np.polyfit(x[fit], y[fit], 1)[0]
    icpt = [np.polyfit(x[fit], r[fit], 1)[1] for r in m]
    return dict(slope=slope, R2=np.corrcoef(x[fit], y[fit])[0, 1] ** 2, LOD=3.3 * np.std(icpt, ddof=1) / abs(slope))


def held_out(m, x, fit):
    x = np.asarray(x, float)
    p = []
    for h in range(len(m)):
        b, a = np.polyfit(x[fit], np.delete(m, h, 0).mean(0)[fit], 1)
        p.append((m[h] - a) / b)
    p, y = np.array(p), np.tile(x, (len(m), 1))
    k = y > 0
    return p, spearmanr(p.ravel(), y.ravel()).statistic, 1 - ((p[k] - y[k]) ** 2).sum() / ((y[k] - y[k].mean()) ** 2).sum()


def main():
    q = pd.read_csv(DATA / "qc_final.csv")
    d = np.load(DATA / "spectra.npz")
    f, names, s = d["frequency_hz"], list(d["features"].astype(str)), d["scan_spectra"]
    rows = []
    for e, (num, den, fit) in RATIOS.items():
        at = lambda c: s[q.spectrum_index, names.index(c[0]), np.argmin(abs(f - c[1]))]
        q["x"] = at(num) / at(den)
        g = q[(q.exp == e) & ~q.extra]
        runs = sorted(g.run.unique())
        cell = lambda t, r, l: t.x[(t.run == r) & (t.code == f"C{l}")].to_numpy()
        five = np.array([[cell(g, r, l) for l in range(6)] for r in runs])  # runs x levels x sweeps
        passed = np.array([[cell(g[g.qc_keep], r, l).mean() for l in range(6)] for r in runs])
        cases = {e: (five, passed, fit)}
        again = q[(q.exp == e) & q.extra & (q.code == "C5")]
        if e == "EPI":
            cases = {e: (five, passed, fit), "EPI, original highest level": (five, passed, list(range(6)))}
            if again.droplet_id.nunique() == len(runs):  # highest level measured again, one droplet per run
                v, w = five.copy(), passed.copy()
                for i, (_, t) in enumerate(again.groupby("droplet_id")):
                    v[i, 5], w[i, 5] = t.x, t.x[t.qc_keep].mean()
                cases["EPI, highest level measured again"] = (v, w, list(range(6)))
        for name, (v, w, k) in cases.items():
            t = np.stack([trim(v[:, l]) for l in range(6)], 1)
            for data, m in (("all sweeps", v.mean(2)), ("passed quality control", w), ("three of five", t)):
                rows.append(dict(calibration=name, sweeps=data, **calibrate(m, LEVELS[e], k)))
        p, rho, q2 = held_out(passed, LEVELS[e], list(range(6)))  # all six levels, first measurement
        print(f"{e}: held-out runs, rho {rho:.2f}, Q2 {q2:.1f}")
        pd.DataFrame(p, index=runs, columns=LEVELS[e]).to_csv(OUT / f"ratio_held_out_{e}.csv")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "ratio_calibration.csv", index=False)
    print(t.to_string(index=False, float_format="%.4g"))


if __name__ == "__main__":
    main()
