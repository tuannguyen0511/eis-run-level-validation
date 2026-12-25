"""Effect of the size of the search on the chance of a level-mean R2 >= 0.95 and on the LOD.
Usage: python src/search_size.py NOISE null|effect RUNS SETS
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import engine
import lod
import noise_and_tests as S
from config import OUT
from engine import D, NF
from sim_tools import channels as chan, one
ARGS = sys.argv[1:]
nm, part, R, N = (ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3]))
F = S.FAC[nm]
c = S.t(S.C)
f = S.P.f
t0 = time.time()
k1 = int(np.argmin(abs(f - 1000.0)))
rows = []


def spectra(R, gen, ef):
    a = torch.randn(R, 1, S.Db.shape[0], device=D, dtype=torch.float64, generator=gen) @ S.Db
    return S.mu + a + torch.randn(R, 6, F.shape[1], device=D, dtype=torch.float64, generator=gen) @ F.T + ef * (c / 100)[None, :, None]


def sets(gen):
    p = torch.randperm(NF, device=D, generator=gen)
    return {'Z_1': torch.tensor([k1], device=D), 'Z_10': torch.as_tensor(np.round(np.linspace(0, 249, 10)).astype(int), device=D), 'Z_250': torch.arange(250, device=D), 'channels_1500': torch.arange(1500, device=D), **{f'random_{m}': p[:m] for m in (10, 100, 1000, 10000, 100000)}, 'all': None}


for si, (sh, g) in enumerate([('none', 0.0)] if part == 'null' else [(s, g) for s in S.P.E for g in (1.0, 2.0)]):
    gen = torch.Generator(D).manual_seed(20261224 * 11 + ['N1', 'N3'].index(nm) * 1000000 + (part == 'null') * 500000 + si * 1000 + R)
    ef = g * S.EF[sh] if g else torch.zeros(500, device=D, dtype=torch.float64)
    for d in range(N):
        X = S.feats(spectra(R, gen, ef))
        q = sets(gen)
        ch = chan(spectra(400, gen, ef)) if g else None
        for k, ix in q.items():
            x = X if ix is None else X[:, :, ix]
            if not g:
                M = x.mean(0)
                M = M - M.mean(0)
                z = S.zd
                r2 = torch.nan_to_num((z @ M) ** 2 / (M * M).sum(0), nan=0, posinf=0)
                rows.append(dict(set=k, data=d, r2=float(r2.max())))
                continue
            v = lod.estimates(x, c, ('U',))['U']
            j = v['k'] if ix is None else int(ix[v['k']])
            tr = float(lod.Fold(one(ch, j).reshape(400, 6, 1), c).stats(list(range(400)))[0][0])
            rows.append(dict(set=k, shape=sh, g=g, data=d, ok=v['ok'], app=v['app'][0], fix=v['fix'][0], held=v['held'][0], true=tr))
        del X
pd.DataFrame(rows).to_csv(OUT / f'search_size_{part}_{nm}_R{R}.csv', index=False)
print(nm, part, R, N, f'{time.time() - t0:.0f}s', flush=True)
