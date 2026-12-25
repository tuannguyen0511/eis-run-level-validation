"""Size of a change of conductivity that the strict test would have found in the published glucose spectra (100 relabelled data sets).
Usage: python src/glucose_sensitivity.py PERCENT [PERCENT ...]
"""
import sys
DS = [float(x) / 100 for x in sys.argv[1:]]
import time
import numpy as np
import pandas as pd
import torch
import conductivity_change as CC
import published_impedance as M
K, S, D, T = (M.K, M.S, M.D, M.T)
Y = M.YG.cpu().numpy()
lf = np.log10(M.f)
u = lambda x: (x - 5.7) / 1.7
sl = [k[0] for k in M.GK]
m = torch.tensor([(4, 8, 12).index(c) for c in sl], device=D)
t = time.time()
P = [[CC.fit(Y[i, j], M.f) for j in range(4)] for i in range(8)]
if DS[0] == 0:
    e = np.array([[CC.misfit(P[i][j], Y[i, j], M.f) for j in range(4)] for i in range(8)])
    print('misfit of the circuits, log10|Z| and degrees: median', np.median(e, (0, 1)).round(4), 'max', e.max((0, 1)).round(4))


def changed(d):
    return M.ten(np.array([[[Y[i, j] + CC.change(P[i][j], M.f, d * l / 3) for l in range(4)] for j in range(4)] for i in range(8)]), M.dd)


r = []
for d in DS:
    Z = changed(d)
    p = []
    g = M.G(600 + int(10000.0 * d))
    ft = []
    for _ in range(100):
        w = torch.rand(3, 4, device=D, generator=g).argsort(1)[m]
        U = M.feat(Z[torch.arange(8, device=D)[:, None], torch.arange(4, device=D)[None], w], sl)
        j = torch.rand(200, 3, 4, device=D, generator=g).argsort(2)[:, m]
        j[0] = w
        a = M.stat(U, 8, M.ZG, j)
        p.append(T.pval(a.max(1)))
        k = int(((M.ZG[int(a[0].argmax())][w].reshape(1, -1) @ U) ** 2).argmax())
        ft.append(M.name(k))
    r.append(dict(change_percent=100 * d, sets=100, share_found=np.mean(np.array(p) <= 0.05), median_p=np.median(p)))
    print(r[-1], '| most frequent best candidates:', pd.Series(ft).value_counts().head(2).to_dict(), f'{time.time() - t:.0f}s', flush=True)
pd.DataFrame(r).to_csv(M.O / f"glucose_sensitivity_{'_'.join((f'{100 * d:g}' for d in DS))}.csv", index=False)
