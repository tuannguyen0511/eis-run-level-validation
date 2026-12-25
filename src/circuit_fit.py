"""Step 3: equivalent circuit of every kept sweep, and six features per droplet.

Usage: python src/circuit_fit.py [WORKERS]
Circuit: (R0 in series with a constant-phase element Q, n) parallel to C1, in series with L1; 100 Hz to 10 MHz,
residuals weighted by |Z|. Writes data/circuit_fits.csv and data/circuit_features.csv: intercept (at the first kept
sweep) and slope per minute of log10 R0, log10 Q and n across the sweeps of a droplet.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from impedance.models.circuits import CustomCircuit, elements

from config import DATA

elements.circuit_elements.setdefault("np", np)
NAMES = ["R0", "Q", "n", "C1", "L1"]


def start_values(f, z):
    w, y = 2 * np.pi * f, 1 / z
    r = max(z.real.max(), np.median(abs(z)) * 1e-3, 1e-12)
    q = max(np.median(abs(y[:10]) / w[:10] ** 0.85), 1e-18)
    c = max(np.median(abs(y[-10:].imag) / w[-10:]), 1e-18)
    l = max(np.median(np.maximum(z[-10:].imag, 0.01 * abs(z[-10:])) / w[-10:]), 1e-18)
    return np.array([r, q, 0.85, c, l])


def fit(arg):
    f, z = arg
    p0 = start_values(f, z)
    low, high = np.full(5, 1e-30), np.full(5, np.inf)
    low[2], high[2] = 0.5, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = CustomCircuit("p(R0-CPE0,C1)-L1", initial_guess=p0.tolist())
        c.fit(f, z, bounds=(low, high), weight_by_modulus=True, x_scale=p0, diff_step=1e-4, maxfev=3000)
    return dict(zip(NAMES, c.parameters_), median_residual=float(np.median(abs(z - c.predict(f)) / abs(z))))


def line(t, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(t)), t]), y, rcond=None)[0]


def main(workers):
    q = pd.read_csv(DATA / "qc_final.csv")
    q = q[q.qc_keep].reset_index(drop=True)
    d = np.load(DATA / "spectra.npz")
    f, names, x = d["frequency_hz"], list(d["features"].astype(str)), d["scan_spectra"]
    b = (f >= 100) & (f <= 1e7)
    z = x[:, names.index("Z_ohm")] * np.exp(1j * np.deg2rad(x[:, names.index("phase_deg")]))
    with ProcessPoolExecutor(workers) as pool:
        p = pd.DataFrame(list(pool.map(fit, [(f[b], z[i][b]) for i in q.spectrum_index], chunksize=4)))
    p = pd.concat([q[["spectrum_index", "droplet_id", "exp", "run", "time"]], p], axis=1)
    p.to_csv(DATA / "circuit_fits.csv", index=False)

    rows = []
    for name, g in p.groupby("droplet_id"):
        t = pd.to_datetime(g.time)
        t = ((t - t.min()).dt.total_seconds() / 60).to_numpy()
        (r0, r1), (q0, q1), (n0, n1) = (line(t, v) for v in (np.log10(g.R0), np.log10(g.Q), g.n))
        rows.append(dict(droplet_id=name, t0_logR0=r0, t0_logQ=q0, t0_n=n0, slope_logR0=r1, slope_logQ=q1, slope_n=n1))
    pd.DataFrame(rows).to_csv(DATA / "circuit_features.csv", index=False)
    print(len(p), "fits; median relative residual", round(p.median_residual.median(), 4))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
