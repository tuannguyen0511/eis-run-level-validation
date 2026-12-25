"""LOD_w of one fixed feature against the value for new runs, with residuals around the line of each run ("own_lines") and around
one common slope ("common_slope", the formula of the paper). sd: residual SD, cv: relative SD of the slope between runs.
Usage: python src/check_lod_formula.py
"""
import numpy as np
import pandas as pd
from config import OUT
g = np.random.default_rng(1)
o = []
for L in (5,):
    c = np.arange(L) * 1.0
    d = c - c.mean()
    S = d @ d
    for sd in (0.1, 0.5):
        for cv in (0, 0.1, 0.2):
            true = 3.3 * np.sqrt(((L - 2) * sd ** 2 + sd ** 2 + S * cv ** 2) / (L - 1))
            for R in (3, 5, 8):
                N = 4000
                b = 1 + cv * g.standard_normal((N, R, 1))
                x = g.standard_normal((N, R, 1)) + b * c + sd * g.standard_normal((N, R, L))
                m = x.mean(2, keepdims=True)
                sl = (x - m) @ d / S
                tr = (sl.sum(1, keepdims=True) - sl) / (R - 1)
                mt = (m[..., 0].sum(1, keepdims=True) - m[..., 0]) / (R - 1)
                y = (x - mt[..., None]) / tr[..., None] + c.mean()
                y = y - y.mean(2, keepdims=True)
                bh = y @ d / S
                bb = bh.mean(1)
                own = ((y - bh[..., None] * d) ** 2).sum(2)
                old = 3.3 * np.sqrt(own.mean(1) / (L - 2)) / bb
                new = 3.3 * np.sqrt((own.sum(1) + S * ((bh - bb[:, None]) ** 2).sum(1)) / (R * (L - 1) - 1)) / bb
                f = lambda v: round(float(np.median(v / true)), 2)
                o.append((sd, cv, R, f(old), f(new)))
q = pd.DataFrame(o, columns=['sd', 'cv', 'R', 'own_lines', 'common_slope'])
q.to_csv(OUT / 'check_lod_formula.csv', index=False)
print(q.pivot(index=['sd', 'cv'], columns='R'))
