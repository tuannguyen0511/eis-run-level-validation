"""Power of three tests for a change of conductivity, with the noise between repeated injections of the published spectra.
Usage: python src/conductivity_power.py RUNS [SETS HELD_OUT_SETS]
"""
import sys
R = int(sys.argv[1])
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
NH = int(sys.argv[3]) if len(sys.argv) > 3 else 60
import time
import numpy as np
import pandas as pd
import torch
import conductivity_change as CC
import published_impedance as M
K, T = (M.K, M.T)
C6 = K.C6
Z6 = M.ten(np.stack([M.unit(C6), M.unit(np.log10(1 + C6))]))
h = M.ten(C6 / 100, M.dd)
p = CC.fit(M.BASE, M.f)
print('circuit of the mean spectrum: R %.0f ohm, Q %.3g, n %.3f, C %.3g F, L %.3g H, Rs %.3g ohm' % (10 ** p[0], 10 ** p[1], p[2], 10 ** p[3], 10 ** p[4], 10 ** p[5]), '| largest misfit (log10|Z|, degrees)', np.round(CC.misfit(p, M.BASE, M.f), 4), flush=True)
rows = []
for d in (0, 0.001, 0.002, 0.004, 0.008, 0.016):
    g = M.G(int(1000000.0 * d) + R)
    E = M.ten(CC.change(p, M.f, d), M.dd)
    out = []
    t1 = time.time()
    for n in range(NS):
        Y = M.refill(R, 6, g) + h[None, :, None] * E
        ii = K.relabel(R, 6, g, 199)
        U = M.feat(Y)
        a = M.stat(U, R, Z6, ii)
        v = dict(p_two=T.pval(a.max(1)), p_linear=T.pval(a[:, 0]), best=M.best(U, R, Z6[int(a[0].argmax())])[0])
        del U
        if n < NH:
            e = M.evaluate(M.std(Y), C6, ii, chunk=25)
            v.update(p_rho=T.pval(e['rho'], 1e-09), p_level_mean=T.pval(e['R2max'], 1e-06), R2max=e['R2max'][0], Q2=e['Q2'][0])
        out.append(v)
    out = pd.DataFrame(out)
    b = pd.Series([M.name(k) for k in out.best]).value_counts()
    rows.append(dict(runs=R, change_percent=100 * d, sets=len(out), **{k[2:]: (out[k].dropna() <= 0.05).mean() for k in out if k.startswith('p_')}, two_first60=(out.p_two[:NH] <= 0.05).mean(), median_R2max=out.R2max.median(), median_Q2=out.Q2.median()))
    print({k: round(float(v), 3) for k, v in rows[-1].items()}, '| most frequent best:', b.head(1).to_dict(), f'{time.time() - t1:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(M.O / f'conductivity_power_R{R}.csv', index=False)
