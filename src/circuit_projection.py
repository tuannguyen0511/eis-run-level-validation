"""Test that projects the weighted slopes of a spectrum on the derivatives of the equivalent circuit (PHY).
POOL: slopes weighted with the pooled covariance, no projection. PHYE: covariance of other runs only. COMB: smallest p of T1, POOL and PHY.
Usage: python src/circuit_projection.py NOISE SHAPES SIZES RUNS SETS WITH_T1(0 or 1)
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import engine
import fast
import noise_and_tests as S
import within_run_stats as T
from config import OUT
D = S.D
LAM = S.LAM
TP = torch.stack([S.EF[k] for k in ('logQ', 'R0', 'C1', 'n')])


def rankmin(S_):
    """labellings x statistics -> minus the smallest rank p, by sorting"""
    n = len(S_)
    o = []
    for j in range(S_.shape[1]):
        s = S_[:, j].contiguous()
        v = s.sort().values
        o.append((n - torch.searchsorted(v, s - 1e-12 * s.abs())) / n)
    return -torch.stack(o, 1).double().min(1).values


def weighted(X, U, M, dof, tp=TP):
    """X: droplets x 500 (run-centred); U: labellings x droplets; M: rows that define the clutter. Returns whole-spectrum and circuit-projected statistics, labellings x ridge"""
    s = ((M ** 2).sum(0) / dof).sqrt()
    E = M / s
    K = E @ E.T / dof
    ev, V = torch.linalg.eigh(K.cpu())
    ev, V = (ev.to(D), V.to(D))
    k = ev > 1e-09 * ev.max()
    ev = ev[k]
    B = E.T @ V[:, k] / (ev * dof).sqrt()  # 500 x k orthonormal
    b = U @ (X / s)
    p = b @ B
    t = tp / s
    tb = t @ B
    r2 = (b * b).sum(1) - (p * p).sum(1)
    bt = b @ t.T - p @ tb.T
    tt = t @ t.T - tb @ tb.T
    w = []
    h = []
    for l in LAM:
        w.append((p * p / (ev + l)).sum(1) + r2 / l)
        c = p / (ev + l) @ tb.T + bt / l
        G = tb / (ev + l) @ tb.T + tt / l
        h.append((torch.linalg.solve(G, c.T).T * c).sum(1))
    return (torch.stack(w, 1), torch.stack(h, 1))


def stats(Y, ext, ne, idx, z=None):
    R, L, _ = Y.shape
    X = (Y - Y.mean(1, keepdim=True)).flatten(0, 1)
    U = (S.zd if z is None else z)[T.inverse(idx)].reshape(len(idx), R * L) / np.sqrt(R)
    o = {}
    a, b = weighted(X, U, torch.cat([X, ext]), R * (L - 1) + ne)
    c, d = weighted(X, U, ext, ne)
    o['POOL_A'] = rankmin(a)
    o['PHY_A'] = rankmin(b)
    o['PHYE_A'] = rankmin(d)
    o['PHY_each'] = b
    return o


if __name__ == '__main__':
    AR = sys.argv[1:]
    O = OUT / 'circuit_projection'
    O.mkdir(exist_ok=True)
    ns, ss, gs, rs = [v.split(',') for v in AR[:4]]
    N, w1 = (int(AR[4]), int(AR[5]))
    ss = list(S.P.E) if ss == ['all'] else ss
    for R in map(int, rs):
        for g in map(float, gs):
            for nm in ns:
                for sh in ss if g > 0 else ss[:1]:
                    f = O / f"{('T1' if w1 else 'light')}_{nm}_{sh}_g{g:g}_R{R}.csv"
                    if f.exists():
                        continue
                    t0 = time.time()
                    gen = torch.Generator(D).manual_seed(S.seed_of(nm, sh, g, R))
                    rows = []
                    for d in range(N):
                        Y, ext, ne = S.noise(nm, R, gen)
                        Y = Y + (g * S.EF[sh])[None, None] * (S.t(S.C) / 100)[None, :, None]
                        idx = engine.permutations(R, 199, gen)
                        o = stats(Y, ext, ne, idx)
                        r = dict(noise=nm, shape=sh, g=g, runs=R, data=d)
                        for j, l in enumerate(LAM):
                            r[f'PHY{l:g}'] = T.pval(o['PHY_each'][:, j].cpu().numpy(), 1e-12)
                        if w1:
                            U = fast.prep(S.feats(Y))
                            a = fast.all_t(U, S.z, idx, R, 6, want=('T1',))['T1']
                            del U
                            r['T1'] = T.pval(a)
                            t = torch.as_tensor(a, device=D).double()
                            o['COMB'] = rankmin(torch.stack([rankmin(t[:, None]), o['POOL_A'], o['PHY_A']], 1))
                        for k in ('POOL_A', 'PHY_A', 'PHYE_A', 'COMB'):
                            if k in o:
                                r[k] = T.pval(o[k].cpu().numpy(), 1e-12)
                        rows.append(r)
                    q = pd.DataFrame(rows)
                    q.to_csv(f, index=False)
                    print(f'{nm} {sh:7s} g={g:g} R={R} n={N} {time.time() - t0:.0f}s | ' + ' '.join((f'{c} {(q[c] <= 0.05).mean():.2f}' for c in q.columns[5:])), flush=True)
