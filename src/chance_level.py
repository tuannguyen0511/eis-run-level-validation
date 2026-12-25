"""Chance that the best of m unrelated features reaches a level-mean R2 >= 0.95: exact value and Monte Carlo check.
Usage: python src/chance_level.py
"""
import numpy as np
import pandas as pd
from scipy.stats import beta
from config import OUT
rng = np.random.default_rng(20261223)
rows = []
for L in (4, 5, 6, 8, 10):
    c = np.array([0, 1, 10, 30, 50, 100.0]) if L == 6 else np.linspace(0, 1, L)
    c = (c - c.mean()) / np.linalg.norm(c - c.mean())
    p = beta.sf(0.95, 0.5, (L - 2) / 2)
    for m in (1, 10, 100, 1000, 10000, 100000, 1312500):
        r = dict(levels=L, m=m, p_exact=-np.expm1(m * np.log1p(-p)))
        for R in (3, 20):
            if m <= 1000:
                k = 2000000 // m
                h = 0
                for _ in range(10):
                    y = rng.normal(size=(k // 10, m, L)) / np.sqrt(R) if m > 1 else rng.normal(size=(k // 10, 1, L))
                    y = y - y.mean(2, keepdims=True)
                    h += (((y @ c) ** 2 / (y ** 2).sum(2)).max(1) >= 0.95).sum()
                r[f'mc_R{R}'] = h / (k // 10 * 10)
        rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(OUT / 'chance_level.csv', index=False)
print(d.to_string())
