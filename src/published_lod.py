"""In-sample and run-held-out LOD for the published Raman and impedance spectra.
Usage: python src/published_lod.py ILSdata.csv     needs data/external_spectra.npz (read_cambridge.py)
"""
import sys
import itertools
import numpy as np
import pandas as pd
import torch
import engine
import lod
from config import DATA, OUT
from engine import D
CSV = sys.argv[1]
NPZ = DATA / 'external_spectra.npz'
gen = torch.Generator(D).manual_seed(20261224)
t = lambda v: torch.as_tensor(np.asarray(v, float), device=D)


def feats(Y):
    F = Y.shape[1]
    i, j = torch.triu_indices(F, F, 1, device=D)
    ok = (Y > 0).all(0)[j]
    return torch.cat((Y, Y[:, i[ok]] / Y[:, j[ok]], Y[:, i] - Y[:, j]), 1)


def perm(R, L, P, same=False):
    if same:
        a = torch.tensor(list(itertools.permutations(range(L))), device=D)
        return a[:, None].expand(-1, R, -1)
    i = torch.rand(P + 1, R, L, device=D, generator=gen).argsort(2)
    i[0] = torch.arange(L, device=D)
    return i


def rotate(X, c):
    """two runs train, the third gives the true LOD-W; rule W"""
    F = lod.Fold(X, c)
    o = []
    for h in range(3):
        T = [r for r in range(3) if r != h]
        k, _ = F.select(T, ('W',))['W']
        app = float(F.stats(T, [k])[2])
        tr = float(F.stats([h], [k])[2])
        sl = float(F.b[h, k] * F.b[T][:, k].mean())
        v = [F.convert(T[a], [T[1 - a]], F.select([T[1 - a]], ('W',))['W'][0]) for a in (0, 1)]
        fx = [F.convert(T[a], [T[1 - a]], k) for a in (0, 1)]
        o.append((app, lod.pooled(fx), lod.pooled(v), tr if sl > 0 else lod.INF))
    return o


d = pd.read_csv(CSV)
TR = [f'C{i}' for i in range(10)]
A = []
B = []
for (lab, m), g in d.groupby(['labcode', 'method']):
    X0 = g.iloc[:, 9:].to_numpy(float)
    keep = ~np.isnan(X0).any(0)
    con = g.groupby('sample').conc.first()
    q = lambda s, b: ((g['sample'] == s) & (g.batch == b)).to_numpy()
    if not all((q(s, b).any() for s in TR + [f'X{i}' for i in range(1, 6)] for b in (1, 2, 3))):
        continue
    Y = np.array([[np.median(X0[q(s, b)][:, keep], 0) for s in TR] for b in (1, 2, 3)])
    c = t(con[TR])
    X = feats(t(Y).flatten(0, 1)).reshape(3, 10, -1)
    e = f'{lab} {m}'
    for h, v in enumerate(rotate(X, c)):
        A.append((e, h, *v))
    for L in (6, 10):
        x = feats(t(Y[:, :L]).flatten(0, 1)).reshape(3, L, -1)
        z = lod.estimates(x, c[:L])
        ch = lod.chance(x, c[:L], perm(3, L, 199))
        top = float(c[L - 1])
        r = dict(experiment=e, L=L, top=top)
        for j, (u, n) in enumerate((('U', 0), ('UI', 1), ('W', 2))):
            r |= {u + '_app': z[u]['app'][n] if z[u]['ok'] else lod.INF, u + '_held': z[u]['held'][n], u + '_fix': z[u]['fix'][n], u + '_chance': float(ch[1:, j].sort().values[9]), u + '_p': float((ch[:, j] <= ch[0, j] * (1 + 1e-09)).double().mean())}
        B.append(r)
    print(e, flush=True)
A = pd.DataFrame(A, columns=['experiment', 'held', 'app', 'fix', 'est', 'true'])
A.to_csv(OUT / 'raman_lod_reference.csv', index=False)
pd.DataFrame(B).to_csv(OUT / 'raman_lod.csv', index=False)
z = np.load(NPZ)
ix = np.round(1 + np.arange(250) * (2045 / 249)).astype(int)
C = []


def channels(p, sel):
    q = np.ones(len(z[p + '_x']), bool)
    for k, v in sel.items():
        q &= z[p + '_' + k] == v
    if not q.any():
        return None
    l, h = (np.median(z[p + '_logz'][q], 0)[ix], np.radians(np.median(z[p + '_ph'][q], 0)[ix]))
    m = 10 ** l
    return np.r_[m, m * np.cos(h), m * np.sin(h), np.cos(h) / m, -np.sin(h) / m, np.degrees(h)]


for name, p, key, fix, lev in (('NaCl', 'a', 'y', {'x': 0}, [0.5, 1, 1.5, 2, 2.5]), ('Na lactate', 'a', 'y', {'x': 1}, [0.5, 1, 1.5, 2, 2.5]), ('glucose, 4 mM NaCl', 'b', 'y', {'x': 4}, [0, 50, 100, 150]), ('glucose, 8 mM NaCl', 'b', 'y', {'x': 8}, [0, 50, 100, 150]), ('glucose, 12 mM NaCl', 'b', 'y', {'x': 12}, [0, 50, 100, 150])):
    Y = [[channels(p, {**fix, key: l, 'e': e}) for l in lev] for e in np.unique(z[p + '_e'])]
    Y = np.array([y for y in Y if all((v is not None for v in y))])
    R, L = Y.shape[:2]
    c = t(lev)
    X = engine.features(t(Y).flatten(0, 1)).reshape(R, L, -1)
    e = lod.estimates(X, c)
    ch = lod.chance(X, c, perm(R, L, 0, True))
    r = dict(series=name, channels=R, top=lev[-1], labellings=len(ch))
    for j, (u, n) in enumerate((('U', 0), ('UI', 1), ('W', 2))):
        r |= {u + '_app': e[u]['app'][n], u + '_held': e[u]['held'][n], u + '_b': e[u]['held'][3], u + '_p': float((ch[:, j] <= ch[0, j] * (1 + 1e-09)).double().mean()), u + '_chance': float(torch.quantile(ch[1:, j], 0.05, interpolation='lower'))}
    if R == 3 and p == 'a':
        r['rot'] = str([tuple((float('%.3g' % a) for a in v)) for v in rotate(X, c)])
    C.append(r)
    print(r, flush=True)
pd.DataFrame(C).to_csv(OUT / 'impedance_lod.csv', index=False)
