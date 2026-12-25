"""Mean spectrum, noise between runs and between droplets, and the simulated relations, estimated from the measured droplets.

No concentration is used. Spectra are vectors of 500 values: log10|Z| and phase (degrees) at 250 frequencies.
The unit g of an effect is the standard deviation of log10|Z| at 1 kHz between runs of the measured data; g = 1 and g = 2
are changes of |Z| of 2.1% and 4.2% in the paper.
"""
import numpy as np
import pandas as pd

from config import DATA

C = np.array([0, 1, 10, 30, 50, 100.0])  # concentrations of the simulated levels
G_UNIT = 0.00886

sweeps = pd.read_csv(DATA / "qc_final.csv")
kept = sweeps[sweeps.qc_keep & ~sweeps.extra]
droplets = pd.read_csv(DATA / "droplets.csv")
droplets = droplets[~droplets.extra & (droplets.exp != "MIX")].reset_index(drop=True)
_z = np.load(DATA / "spectra.npz")
_n = list(_z["features"].astype(str))
f = _z["frequency_hz"][::4]
_s = _z["scan_spectra"][:, :, ::4]
L = np.hstack([_s[:, _n.index("log10_Z")], _s[:, _n.index("phase_deg")]])  # every sweep
Y = np.array([L[kept[kept.droplet_id == d].spectrum_index].mean(0) for d in droplets.droplet_id])

key = (droplets.exp + droplets.run).to_numpy()
runs = pd.unique(key)
run_mean = pd.DataFrame(Y).groupby(key).transform("mean").to_numpy()
RES = Y - run_mean  # droplets, centred within their run
mu = Y.mean(0)
Dw = RES / np.sqrt(len(Y) - len(runs))  # standard normal rows times Dw give the droplet effect
_u = ~pd.Series(key).duplicated().to_numpy()
_m = run_mean[_u]
_e = droplets.exp[_u].to_numpy()
Db = (_m - pd.DataFrame(_m).groupby(_e).transform("mean").to_numpy()) / np.sqrt(len(runs) - len(set(_e)))  # run effect

k1 = np.argmin(abs(f - 1e3))
sb = np.sqrt((Db[:, k1] ** 2).sum())
sw = np.sqrt((Dw[:, k1] ** 2).sum())

par = pd.read_csv(DATA / "circuit_fits.csv")[["R0", "Q", "n", "C1", "L1"]].median()
w = 2j * np.pi * f


def circuit(R0=0, Q=0, n=0, C1=0):
    """Impedance with changes of log10 R0, log10 Q, n and log10 C1."""
    z0 = par.R0 * 10 ** R0 + 1 / (par.Q * 10 ** Q * w ** (par.n + n))
    return w * par.L1 + 1 / (1 / z0 + w * par.C1 * 10 ** C1)


def change(**k):
    r = circuit(**k) / circuit()
    return np.r_[np.log10(abs(r)), np.degrees(np.angle(r))]


_ref = np.log10(abs(circuit(Q=0.01)[k1] / circuit()[k1])) / 0.01


def effect(g):
    """6 x 500: change of Q in proportion to the concentration, g units of log10|Z| at 1 kHz at the highest level."""
    return np.array([change(Q=-g * sb * c / abs(_ref)) for c in C / 100])


def _band(f0, width=0.3):
    return np.r_[np.exp(-0.5 * ((np.log10(f) - f0) / width) ** 2), np.zeros(250)]


# Six types of change, scaled to a largest change of log10|Z| of G_UNIT at the highest level
E = {"logQ": change(Q=-0.01), "R0": change(R0=0.01), "C1": change(C1=0.01), "n": change(n=-0.002), "bump3k": _band(3.5), "bump1M": _band(6.0)}
E = {k: v / abs(v[:250]).max() * G_UNIT for k, v in E.items()}
