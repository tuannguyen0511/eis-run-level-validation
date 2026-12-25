"""Change of a spectrum when the conductivity of the solution changes, from a circuit fitted to the spectrum:
Rs + jwL + 1/(jwC + 1/(R + 1/(Q (jw)^n))), R -> R(1 + d). Spectra are log10|Z| and phase (degrees).
"""
import numpy as np
from scipy.optimize import least_squares


def z(p, f):
    R, Q, n, C, L, Rs = (10 ** p[0], 10 ** p[1], p[2], 10 ** p[3], 10 ** p[4], 10 ** p[5])
    w = 2j * np.pi * f
    return Rs + w * L + 1 / (w * C + 1 / (R + 1 / (Q * w ** n)))


vec = lambda x: np.r_[np.log10(abs(x)), np.degrees(np.angle(x))]


def fit(y, f):
    """y: 500 values (log10|Z|, phase in degrees). Best of several starting points"""
    pl = y[np.argmin(abs(y[250:]))]
    b = None
    lo = [1, -10, 0.4, -13, -9, -2]
    hi = [5, -3, 1, -8, -5, 3.5]
    for c in (-11.5, -11, -10.5):
        for q in (-6.5, -5.5):
            r = least_squares(lambda p: np.r_[(vec(z(p, f))[:250] - y[:250]) * 100, (vec(z(p, f))[250:] - y[250:]) / 0.6], [min(max(pl, 1.1), 4.9), q, 0.8, c, -7.5, 0.5], bounds=(lo, hi), x_scale=[0.3, 0.5, 0.1, 0.3, 0.5, 1])
            if b is None or r.cost < b.cost:
                b = r
    return b.x


def change(p, f, d):
    q = p.copy()
    q[0] += np.log10(1 + d)
    v = vec(z(q, f)) - vec(z(p, f))
    return v


def misfit(p, y, f):
    r = vec(z(p, f)) - y
    return (abs(r[:250]).max(), abs(r[250:]).max())
