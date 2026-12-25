"""Positive control: the time order of the five sweeps of a droplet as a known relation.
Usage: python src/sweep_control.py ref 5     or     python src/sweep_control.py RUNS true|shuffled SETS 5
"""
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import circuit_projection as B
import engine
import fast
import noise_and_tests as S
import within_run_stats as T
from config import DATA, OUT
AR = sys.argv[1:]
D = S.D
A = S.A
L = int(AR[-1])
C = torch.arange(L, device=D, dtype=torch.float32)
z = T.unit(C.cpu().numpy())
zd = z.double()
q = pd.read_csv(DATA / 'qc_final.csv')
q = q[~q.extra]
q['t'] = pd.to_datetime(q.time)
q = q.sort_values(['droplet_id', 't'], kind='stable')
g = q.groupby('droplet_id', sort=False)
full = [k for k, v in g if len(v) == 5 and v.qc_keep.all()]
assert all((g.get_group(k).t.is_monotonic_increasing for k in full))
Y = S.t(np.array([A.L[g.get_group(k).spectrum_index.to_numpy()][-L:] for k in full]))
RUN = np.array([g.get_group(k).run.iloc[0] + '|' + g.get_group(k).exp.iloc[0] for k in full])
ur = pd.unique(RUN)


def perms(R, P, gen):
    i = torch.rand(P + 1, R, L, device=D, generator=gen).argsort(2)
    i[0] = torch.arange(L, device=D)
    return i


def nested(X, idx, chunk=50):
    """engine.evaluate for five levels: level-mean R2 of the LOD-ranked feature and held-out rho"""
    R = X.shape[0]
    c = C
    nc = (c - c.mean()).norm()
    cz = (c - c.mean()) / nc
    o = dict(sel=[], rho=[])
    for w in idx.split(chunk):
        s = 0
        b1 = 0
        b2 = 0
        for r in range(R):
            y = X[r][w[:, r]]
            s = s + y
            b1 = b1 + y[:, 0]
            b2 = b2 + y[:, 0] ** 2
        o['sel'].append(engine._fit(s / R, b1, b2, R, cz)[1])
        H = []
        for r in range(R):
            y = X[r][w[:, r]]
            k, _, _, sxy, mb, _ = engine._fit((s - y) / (R - 1), b1 - y[:, 0], b2 - y[:, 0] ** 2, R - 1, cz)
            x = y.gather(2, k[:, None, None].expand(-1, L, 1))[:, :, 0]
            H.append((x - mb[:, None]) / (sxy / nc)[:, None] + c.mean())
        o['rho'].append(S.spear(torch.stack(H, 1).double().flatten(1), R, L))
    return {k: torch.cat(v).cpu().numpy() for k, v in o.items()}


if __name__ == '__main__':
    if AR[0] == 'ref':
        gen = torch.Generator(D).manual_seed(20261230)
        n = len(Y)
        print(n, 'droplets with five passed sweeps from', len(ur), 'runs')
        X = S.feats(Y)
        torch.cuda.empty_cache()
        X.sub_(X.mean(1, keepdim=True))
        s = sum(((x * x).sum(0) for x in X)).sqrt()
        U = torch.empty(X.shape, dtype=torch.float32, device=D)
        for i in range(n):
            U[i] = torch.nan_to_num(X[i] / s, nan=0, posinf=0, neginf=0).float()
        del X
        U = U.flatten(0, 1)
        torch.cuda.empty_cache()
        idx = perms(n, 9999, gen)
        a = []
        for w in z[T.inverse(idx)].reshape(10000, n * L).split(100):
            a.append((w @ U).abs().amax(1))
        a = (torch.cat(a) ** 2 / n).cpu().numpy()
        a = a.astype(float)
        d = (Y - Y.mean(1, keepdim=True)).cpu().numpy()
        sl = np.einsum('dlf,l->df', d, zd.cpu().numpy())
        f = S.P.f
        ch = (Y[:, -1] - Y[:, 0]).cpu().numpy()
        j = [int(np.argmin(abs(f - v))) for v in (10, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0)]
        o = dict(droplets=n, runs=len(ur), r2B=float(a[0]), p=float((1 + (a[1:] >= a[0] - 1e-07).sum()) / len(a)), crit95=float(np.quantile(a[1:], 0.95)), median_change_percent={f'{f[i]:.3g} Hz': float(100 * (10 ** np.median(ch[:, i]) - 1)) for i in j}, share_same_sign={f'{f[i]:.3g} Hz': float(max((sl[:, i] > 0).mean(), (sl[:, i] < 0).mean())) for i in j})
        print(json.dumps(o, indent=1))
        (OUT / f'sweep_control_reference_{L}.json').write_text(json.dumps(o, indent=1))
    else:
        R, mode, N = (int(AR[0]), AR[1], int(AR[2]))
        rng = np.random.default_rng(20261230 + R)
        gen = torch.Generator(D).manual_seed(20261230 + R * 10 + (mode == 'shuffled') + L * 1000)
        rows = []
        t0 = time.time()
        for d in range(N):
            pick = [rng.choice(np.flatnonzero(RUN == u)) for u in rng.choice(ur, R, replace=False)]
            y = Y[pick]
            if mode == 'shuffled':
                ix = torch.rand(R, L, device=D, generator=gen).argsort(1)
                y = torch.stack([y[r][ix[r]] for r in range(R)])
            idx = perms(R, 199, gen)
            X = S.feats(y)
            U = fast.prep(X)
            a = fast.all_t(U, z, idx, R, L, want=('T1', 'T2', 'T3'))
            del U
            r = dict(runs=R, mode=mode, data=d, r2B=a['T1'][0], R2max=a['T3'][0], **{k: T.pval(v) for k, v in a.items()})
            e = nested(engine.standardise(X.flatten(0, 1)).reshape(R, L, -1), idx)
            r['selected_R2'] = T.pval(e['sel'])
            r['held_out_rho'] = T.pval(e['rho'], 1e-09)
            del X
            old = S.zd
            S.zd = zd
            Yc = (y - y.mean(1, keepdim=True)).flatten(0, 1)
            m = S.multi(y, Yc, R * (L - 1), idx)
            S.zd = old
            for k in ('ASCA', 'VASCA', 'RHT_A', 'PLS', 'T1_channel'):
                r[k] = T.pval(m[k].cpu().numpy(), 1e-12)
            U5 = zd[T.inverse(idx)].reshape(200, R * L) / np.sqrt(R)
            r['PHY_in'] = T.pval(B.rankmin(B.weighted(Yc, U5, Yc, R * (L - 1))[1]).cpu().numpy(), 1e-12)
            rows.append(r)
        q = pd.DataFrame(rows)
        q.to_csv(OUT / f'sweep_control_{mode}_L{L}_R{R}.csv', index=False)
        print(f'{mode} L={L} R={R} n={N} {time.time() - t0:.0f}s median best level-mean R2 {q.R2max.median():.4f} | ' + ' '.join((f'{c} {(q[c] <= 0.05).mean():.2f}' for c in q.columns[5:])), flush=True)
