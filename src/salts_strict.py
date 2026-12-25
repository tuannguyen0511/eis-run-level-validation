"""Strict tests for each salt: the 120 orders of the solutions, the same order in all channels.
Usage: python src/salts_strict.py
"""
import numpy as np
import published_impedance as M
a = M.first(M.allperm(5, 1)).expand(-1, 3, -1)
for s, l in ((0, 'NaCl'), (1, 'Na lactate')):
    Y, _ = M.YS[s]
    U = M.feat(Y)
    v = M.stat(U, 3, M.ZS, a)
    w = v.max(1)
    print('crit W', np.quantile(w[1:], 0.95))
    e = M.evaluate(M.std(Y), M.SC, a, nested=False)
    m = e['R2max']
    print(l, 'W r2', w[0], 'p', M.T.pval(w), 'linear p', M.T.pval(v[:, 0]), '| level mean', m[0], 'p', M.T.pval(m, 1e-06), 'crit', np.quantile(m[1:], 0.95), 'share >=.95', (m[1:] >= 0.95).mean())
