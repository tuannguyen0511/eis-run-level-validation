"""Power of six tests by type and size of the change, five runs.
W within-run R2, L largest level-mean R2, Ad and Vd ASCA and VASCA after a first derivative and SNV, H regularised Hotelling, C circuit projection.
Usage: python src/power_by_type.py curve N3|N4 SETS     or     python src/power_by_type.py share SHARE_OF_SMOOTH_NOISE SETS
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import circuit_projection as B
import engine
import fast
import noise_and_tests as S
import within_run_stats as T
from config import OUT
from engine import D
from sim_tools import factor, smooth_covariance as sigma
ARGS = sys.argv[1:]
from scipy.signal import savgol_filter
A = torch.tensor(savgol_filter(np.eye(250), 7, 2, deriv=1, axis=0), device=D)


def dsnv(Y):
    return torch.cat([(y @ A.T - (y @ A.T).mean(-1, keepdim=True)) / (y @ A.T).std(-1, keepdim=True) for y in (Y[..., :250], Y[..., 250:])], -1)


def two(Y, idx):
    R, L, _ = Y.shape
    X = (Y - Y.mean(1, keepdim=True)).flatten(0, 1)
    nu = R * (L - 1)
    U = S.zd[T.inverse(idx)].reshape(len(idx), R * L) / np.sqrt(R)
    X = torch.nan_to_num(X / ((X ** 2).sum(0) / nu).sqrt(), nan=0, posinf=0, neginf=0)
    b = (U @ X) ** 2
    bs = b.sort(1, descending=True).values.cumsum(1)
    return (b.sum(1), S.minp(torch.stack([bs[:, m - 1] / (nu * m - bs[:, m - 1]) for m in S.MS], 1)))


mode = ARGS[0]
N = int(ARGS[2])
nm = 'N3' if mode == 'share' else ARGS[1]
LOC = ('R0', 'C1', 'bump1M', 'bump3k')
if mode == 'share':
    a = float(ARGS[1])
    S.FAC['N3'] = factor(sigma(a))
    cells = [(s, 0.25) for s in LOC] + [(s, 2.0) for s in ('logQ', 'n')] + [('logQ', 0.0)]
else:
    a = -1
    cells = [(s, g) for s in LOC for g in (0.125, 0.25, 0.5)] + [(s, g) for s in ('logQ', 'n') for g in (0.5, 1.0, 2.0, 4.0)] + [('logQ', 0.0)]
out = OUT / f'power_by_type_{mode}_{ARGS[1]}.csv'
rows = []
R = 5
for ci, (sh, g) in enumerate(cells):
    gen = torch.Generator(D).manual_seed(20261224 * 13 + int(1000 * max(a, 0)) * 10000 + (nm == 'N4') * 7000000 + ci * 100)
    t0 = time.time()
    for d in range(N):
        Y, ext, ne = S.noise(nm, R, gen)
        Y = Y + (g * S.EF[sh])[None, None] * (S.t(S.C) / 100)[None, :, None]
        idx = engine.permutations(R, 199, gen)
        U = fast.prep(S.feats(Y))
        w = fast.all_t(U, S.z, idx, R, 6, want=('T1', 'T3'))
        del U
        r = dict(noise=nm, share=a, shape=sh, g=g, data=d, W=T.pval(w['T1']), L=T.pval(w['T3']))
        p, v = two(dsnv(Y), idx)
        r['Ad'] = T.pval(p.cpu().numpy(), 1e-12)
        r['Vd'] = T.pval(v.cpu().numpy(), 1e-12)
        r['H'] = T.pval(S.multi(Y, ext, ne, idx)['RHT_A'].cpu().numpy(), 1e-12)
        r['C'] = T.pval(B.stats(Y, ext, ne, idx)['PHY_A'].cpu().numpy(), 1e-12)
        rows.append(r)
    q = pd.DataFrame(rows[-N:])
    print(nm, a, sh, g, f'{time.time() - t0:.0f}s', {k: round(float((q[k] <= 0.05).mean()), 2) for k in ('W', 'L', 'Ad', 'Vd', 'H', 'C')}, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
