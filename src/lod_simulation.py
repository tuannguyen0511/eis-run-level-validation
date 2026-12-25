"""LOD after a search in simulated spectra, against the LOD of the same feature in 400 new runs.
Usage: python src/lod_simulation.py A|B NOISE SIZE RUNS SETS [SLOPE_CV]
A: in-sample (app), run-held-out with a fixed feature (fix) and run-held-out LOD with the search repeated (held), and the true value.
B: lowest LOD of the search compared with permuted labels. SLOPE_CV: SD of the slope between runs, relative to its mean.
Example: python src/lod_simulation.py A N3 2 5 200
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
from sim_tools import channels as chan, one
AR = sys.argv[1:]
part, nm, g, R, N = (AR[0], AR[1], float(AR[2]), int(AR[3]), int(AR[4]))
CV = float(AR[5]) if len(AR) > 5 else 0.0
out = OUT / 'lod_simulation'
out.mkdir(exist_ok=True)
D = S.D
c = S.t(S.C)
F = S.FAC[nm]
SH = list(S.P.E) if g else ['none']
t0 = time.time()
NEW = 400


def slopes(R, gen):
    return 1.0 if CV == 0 else 1 + CV * torch.randn(R, 1, 1, device=D, dtype=torch.float64, generator=gen)


def spectra(R, gen, ef):
    a = torch.randn(R, 1, S.Db.shape[0], device=D, dtype=torch.float64, generator=gen) @ S.Db
    b = torch.randn(R, 6, F.shape[1], device=D, dtype=torch.float64, generator=gen) @ F.T
    return S.mu + a + b + ef * (c / 100)[None, :, None] * slopes(R, gen)


rows = []
for si, sh in enumerate(SH):
    gen = torch.Generator(D).manual_seed(20261224 * 7 + (0 if part == 'A' else 500000) + ['N1', 'N3'].index(nm) * 100000 + si * 10000 + int(g * 10) * 100 + R)
    ef = g * S.EF[sh] if g else torch.zeros(500, device=D, dtype=torch.float64)
    for d in range(N):
        X = S.feats(spectra(R, gen, ef))
        r = dict(noise=nm, shape=sh, g=g, runs=R, data=d)
        if part == 'A':
            e = lod.estimates(X, c)
            ch = chan(spectra(NEW, gen, ef)) if g else None
            for q, v in e.items():
                r |= {f'{q}_ok': v['ok'], f'{q}_same': v['same'], f'{q}_k': v['k'], f'{q}_b': v['held'][3]}
                tr = [float(x[0]) for x in lod.Fold(one(ch, v['k']).reshape(NEW, 6, 1), c).stats(list(range(NEW)))[:3]] if g else [np.nan] * 3
                for j, n in enumerate('BIW'):
                    r |= {f'{q}_{n}_app': v['app'][j], f'{q}_{n}_fix': v['fix'][j], f'{q}_{n}_held': v['held'][j], f'{q}_{n}_true': tr[j]}
        else:
            v = lod.chance(X, c, engine.permutations(R, 199, gen))
            r |= {f'{q}_{n}': f(v[:, j]) for j, q in enumerate(('U', 'UI', 'W')) for n, f in (('obs', lambda x: float(x[0])), ('p', lambda x: float((x <= x[0] * (1 + 1e-09)).sum() / len(x))), ('q05', lambda x: float(x[1:].sort().values[9])))}
        rows.append(r)
pd.DataFrame(rows).to_csv(out / f"{part}_{nm}_g{g:g}_R{R}{(f'_cv{CV:g}' if CV else '')}.csv", index=False)
print(part, nm, g, R, N, f'{time.time() - t0:.0f}s', flush=True)
