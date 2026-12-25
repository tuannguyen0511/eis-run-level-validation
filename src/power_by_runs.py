"""Power of four statistics against the number of runs, empirical noise, change of Q, and the chance of a level-mean R2 >= 0.95.
R2max: largest level-mean R2. R2: level-mean R2 of the feature from the LOD-ranked search. rho, Q2: prediction of held-out runs.
Usage: python src/power_by_runs.py [SETS]   (default: 400 data sets without and 200 with a relation, as in the paper)
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
from config import OUT
from engine import D, NF, evaluate, features, permutations, standardise
from model import C, Db, Dw, effect, mu, sb, sw
RUNS = [3, 4, 5, 8, 12, 20]
G = [0, 0.5, 1, 2, 4]
PRE = [1, 10, 100, 1000, 10000, 100000, NF]
SEED = 20261223
t = lambda v: torch.as_tensor(v, device=D, dtype=torch.float64)
mu_, Db_, Dw_ = (t(mu), t(Db), t(Dw))


def draw(R, g, gen):
    a = torch.randn(R, 1, len(Db), device=D, dtype=torch.float64, generator=gen) @ Db_
    b = torch.randn(R, 6, len(Dw), device=D, dtype=torch.float64, generator=gen) @ Dw_
    s = (mu_ + a + b + t(effect(g))).reshape(-1, 500)
    l, p = (s[:, :250], s[:, 250:])
    m = 10 ** l
    h = torch.deg2rad(p)
    co, si = (torch.cos(h), torch.sin(h))
    return features(torch.cat((m, m * co, m * si, co / m, -si / m, p), 1))


def cell(R, g, N, seed, pre):
    gen = torch.Generator(D).manual_seed(seed)
    cg = torch.Generator(D).manual_seed(seed + 1)
    rows = []
    pp = []
    for d in range(N):
        X = draw(R, g, gen)
        if pre:
            X = X[:, torch.randperm(NF, device=D, generator=cg)]
        x = standardise(X).reshape(R, 6, -1)
        del X
        a = evaluate(x, C, permutations(R, 199, gen), chunk=50, prefix=PRE if pre else None)
        P = lambda k: (1 + (a[k][1:] >= a[k][0] - 1e-07).sum()) / 200
        rows.append(dict(runs=R, g=g, data=d, R2=a['R2'][0], R2max=a['R2max'][0], rho=a['rho'][0], Q2=a['Q2'][0], p_R2=P('R2'), p_R2max=P('R2max'), p_rho=P('rho'), p_Q2=P('Q2'), null095=(a['R2max'][1:] >= 0.95).mean()))
        if pre:
            pp.append((a['pre'] >= 0.95).mean(0))
    return (pd.DataFrame(rows), np.array(pp))


if __name__ == '__main__':
    print(f'SD of log10|Z| at 1 kHz: between runs {sb:.5f}, between droplets {sw:.5f}')
    FEW = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    O = OUT / 'power_by_runs'
    O.mkdir(exist_ok=True)
    T = time.time()
    for g in G:
        for R in RUNS:
            p = O / f'cell_R{R}_g{g}.csv'
            if p.exists():
                continue
            t0 = time.time()
            N = FEW or (400 if g == 0 else 200)
            r, pp = cell(R, g, N, SEED * 100 + int(g * 10) * 100 + R * 2, g == 0)
            if g == 0:
                pd.DataFrame(pp, columns=PRE).to_csv(O / f'prefix_R{R}.csv', index=False)
            r.to_csv(p, index=False)
            print(f'R={R} g={g}: {time.time() - t0:.0f}s ({(time.time() - t0) / N:.2f}/set) R2 med {r.R2.median():.3f} | R2>=.95 {(r.R2max >= 0.95).mean():.2f} | p_R2<=.05 {(r.p_R2 <= 0.05).mean():.2f} | Q2>0 {(r.Q2 > 0).mean():.2f} | p_rho<=.05 {(r.p_rho <= 0.05).mean():.2f} | null095 {r.null095.mean():.3f}', flush=True)
    print('DONE', round(time.time() - T), 's')
