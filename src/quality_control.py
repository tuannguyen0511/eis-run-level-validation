"""Step 2: quality control without any concentration label.

Usage: python src/quality_control.py
Reads data/spectra.npz and data/sweeps.csv. Writes data/qc_final.csv (one row per sweep) and data/droplets.csv.

A sweep is excluded if
- its |Z| at the lowest frequency (10 Hz) differs from the median of the regular sweeps of its run by more than
  five median absolute deviations,
- it repeats the spectrum of an earlier sweep of the same droplet, or
- the largest relative residual of a linear Kramers-Kronig fit (30 RC elements, 100 Hz to 10 MHz) is above 2%.
"""
import numpy as np
import pandas as pd
from impedance import validation
from impedance.models.circuits import elements

from config import DATA, LEVELS

elements.circuit_elements.setdefault("np", np)  # needed by impedance.py 1.7.1 with NumPy 2


def screen_10hz(z, sweeps):
    flag = np.zeros(len(z), bool)
    for _, g in sweeps.groupby(["exp", "screen_with"]):
        i = g.index.to_numpy()
        regular = i[~g.extra.to_numpy()]
        ref = regular if len(regular) else i  # a run made of extra droplets is its own reference
        m = np.median(z[ref])
        flag[i] = np.abs(z[i] - m) > 5 * np.median(np.abs(z[ref] - m))
    return flag


def duplicates(spectra, sweeps):
    flag = np.zeros(len(sweeps), bool)
    for _, g in sweeps.sort_values("time", kind="stable").groupby("droplet_id"):
        seen = set()
        for i in g.index:
            key = spectra[i].tobytes()
            flag[i] = key in seen
            seen.add(key)
    return flag


def kramers_kronig(f, z):
    """Largest relative residual of the fit."""
    fit = validation.linKK(f, z, c=None, max_M=30, fit_type="complex", add_cap=True)[2]
    return float(np.max(np.abs(z - fit) / np.abs(z)))


def main():
    s = pd.read_csv(DATA / "sweeps.csv")
    d = np.load(DATA / "spectra.npz")
    f, names, x = d["frequency_hz"], list(d["features"].astype(str)), d["scan_spectra"]
    band = (f >= 100) & (f <= 1e7)
    z = x[:, names.index("Re_ohm")] + 1j * x[:, names.index("Im_ohm")]
    s["spectrum_index"] = np.arange(len(s))
    s["flag_10hz"] = screen_10hz(x[:, names.index("Z_ohm"), 0], s)
    s["flag_duplicate"] = duplicates(x, s)
    s["kk_residual"] = [kramers_kronig(f[band], v[band]) for v in z]
    s["qc_keep"] = ~(s.flag_10hz | s.flag_duplicate | (s.kk_residual > 0.02))
    s.to_csv(DATA / "qc_final.csv", index=False)

    g = s.groupby("droplet_id", sort=True)
    m = g[["exp", "run", "code", "extra"]].first()
    m["first_time"] = pd.to_datetime(g.time.min())
    m["n_kept"] = g.qc_keep.sum()
    m["conc"] = [LEVELS[e][int(c[1])] if e in LEVELS else np.nan for e, c in zip(m.exp, m.code)]
    m["position"] = m.groupby(["exp", "run"]).first_time.rank(method="first").astype(int)
    m.reset_index().to_csv(DATA / "droplets.csv", index=False)
    print(f"{int(s.qc_keep.sum())} of {len(s)} sweeps kept;", s[["flag_10hz", "flag_duplicate"]].sum().to_dict(),
          f"largest Kramers-Kronig residual {s.kk_residual.max():.4f}")


if __name__ == "__main__":
    main()
