"""Power and error rate of the within-run test and of its alternatives on simulated spectra.
Usage: python src/compare_tests.py NOISE SHAPES SIZES RUNS SETS TAG HELD_OUT_SETS
Example: python src/compare_tests.py N3 logQ,R0 0,0.5,1 5 100 main 100 (lists separated by commas; SHAPES can be "all")
"""
import sys
import time
import pandas as pd
import torch
import engine
import fast
import noise_and_tests as S
import within_run_stats as T
from config import OUT


def run(nm, sh, g, R, N, seed, nrho):
    gen = torch.Generator(S.D).manual_seed(seed)
    rows = []
    t0 = time.time()
    w = ('T1', 'T2', 'T3') if R == 5 else ('T1', 'T3')
    for d in range(N):
        Y, ext, ne = S.noise(nm, R, gen)
        Y = Y + (g * S.EF[sh])[None, None] * (S.t(S.C) / 100)[None, :, None]
        idx = engine.permutations(R, 199, gen)
        X = S.feats(Y)
        U = fast.prep(X)
        a = fast.all_t(U, S.z, idx, R, 6, want=w)
        del U
        r = dict(noise=nm, shape=sh, g=g, runs=R, data=d, r2B=a['T1'][0], **{k: T.pval(v) for k, v in a.items()})
        for k, v in S.multi(Y, ext, ne, idx).items():
            r[k] = T.pval(v.cpu().numpy(), 1e-12)
        if d < nrho:
            r['RHO'] = T.pval(engine.evaluate(engine.standardise(X.flatten(0, 1)).reshape(R, 6, -1), S.C, idx, chunk=50)['rho'], 1e-09)
        del X
        rows.append(r)
    q = pd.DataFrame(rows)
    print(f'{nm} {sh:7s} g={g:g} R={R} n={N} {time.time() - t0:.0f}s | ' + ' '.join((f'{c} {(q[c].dropna() <= 0.05).mean():.2f}' for c in q.columns[6:])), flush=True)
    return q


if __name__ == '__main__':
    AR = sys.argv[1:]
    O = OUT / 'compare_tests'
    O.mkdir(exist_ok=True)
    ns, ss, gs, rs = [v.split(',') for v in AR[:4]]
    N, tag, nr = (int(AR[4]), AR[5], int(AR[6]))
    ss = list(S.P.E) if ss == ['all'] else ss
    for R in map(int, rs):
        for g in map(float, gs):
            for nm in ns:
                for sh in ss if g > 0 else ss[:1]:
                    p = O / f'{tag}_{nm}_{sh}_g{g:g}_R{R}.csv'
                    if not p.exists():
                        run(nm, sh, g, R, N, S.seed_of(nm, sh, g, R), nr).to_csv(p, index=False)
