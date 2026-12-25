"""Raman calibrations: strict tests with the same relabelling in all batches, and the LOD checked on other laboratories.
Usage: python src/raman_strict.py ILSdata.csv strict|labs
"""
import sys
import itertools
import time
import numpy as np
import pandas as pd
import torch
import lod
from config import OUT
from raman import D, PRE, TR, d, features, gen, level, multi, perms, prep, pv, rg, t0, unit, within
PART = sys.argv[2]


def cells(g):
    X0 = g.iloc[:, 9:].to_numpy(float)
    keep = ~np.isnan(X0).any(0)
    o = {}
    for s in TR:
        for b in (1, 2, 3):
            q = ((g['sample'] == s) & (g.batch == b)).to_numpy()
            o[s, b] = np.median(X0[q], 0) if q.any() else None
    return (o, keep, g.groupby('sample').conc.first())


if PART == 'strict':
    rows = []
    for (lab, meth), g in d.groupby(['labcode', 'method']):
        o, keep, conc = cells(g)
        for L in (5, 6, 10):
            if any((o[s, b] is None for s in TR[:L] for b in (1, 2, 3))):
                print('skipped', lab, meth, L)
                continue
            Y = np.array([[o[s, b][keep] for s in TR[:L]] for b in (1, 2, 3)])
            c = conc[TR[:L]].to_numpy()
            z = unit(c)
            X = features(torch.tensor(Y, device=D).flatten(0, 1)).reshape(3, L, -1)
            if L < 10:
                idx = perms(3, L, 0, True)
            else:
                i = torch.rand(1000, L, device=D, generator=gen).argsort(1)
                i[0] = torch.arange(L, device=D)
                idx = i[:, None].expand(-1, 3, -1)
            a = within(prep(X), z, idx)
            s, m, h = level(X, c, idx, chunk=20)
            r = dict(experiment=f'{lab} {meth}', L=L, W=pv(a), Lm=pv(m), S=pv(s), H=pv(h, 1e-09))
            for k, f in PRE.items():
                x, v = multi(torch.tensor(f(Y), device=D), z, idx)
                r['ASCA_' + k] = pv(x, 1e-12 * abs(x[0]))
                r['VASCA_' + k] = pv(v, 1e-12)
            rows.append(r)
            del X
        print(lab, meth, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'raman_strict.csv', index=False)
else:
    rows = []
    for meth, gm in d.groupby('method'):
        lab = {}
        for l, g in gm.groupby('labcode'):
            o, keep, conc = cells(g)
            if all((v is not None for v in o.values())):
                lab[l] = (o, keep, conc[TR].to_numpy())
        c = torch.tensor(next(iter(lab.values()))[2], device=D)
        assert all((np.allclose(v[2], c.cpu()) for v in lab.values()))
        keep = np.all([v[1] for v in lab.values()], 0)
        Y = {l: torch.tensor(np.array([[v[0][s, b][keep] for s in TR] for b in (1, 2, 3)]), device=D) for l, v in lab.items()}
        n = int(keep.sum())
        for tr in itertools.combinations(sorted(Y), 3):
            rest = [l for l in Y if l not in tr]
            y = torch.stack([Y[l][rg.integers(3)] for l in tr])
            t = torch.cat([Y[l] for l in rest])
            i, j = torch.triu_indices(n, n, 1, device=D)
            ok = (y > 0).flatten(0, 1).all(0)[j] & (t > 0).flatten(0, 1).all(0)[j]
            ft = lambda v: torch.cat((v, v[:, i[ok]] / v[:, j[ok]], v[:, i] - v[:, j]), 1)
            e = lod.estimates(ft(y.flatten(0, 1)).reshape(3, 10, -1), c, ('U', 'W'))
            G = ft(t.flatten(0, 1)).reshape(len(t), 10, -1)
            for rule, q in (('U', 0), ('W', 2)):
                v = e[rule]
                st = lod.Fold(G[:, :, [v['k']]], c)
                s = st.stats(list(range(len(t))))
                rows.append(dict(method=meth, train=' '.join(tr), rest=len(rest), rule=rule, ok=v['ok'], app=v['app'][q], fix=v['fix'][q], held=v['held'][q], true=float(s[q][0]), sign_ok=bool(s[4][0] * st.b.new_tensor(float(lod.Fold(ft(y.flatten(0, 1)).reshape(3, 10, -1)[:, :, [v['k']]], c).b.mean())) > 0)))
            del G
        print(meth, len(lab), 'labs', f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'raman_labs.csv', index=False)
