"""Tests, chance level and prediction of held-out batches for the published Raman calibrations of adenine
(https://doi.org/10.5281/zenodo.3572359, CC BY 4.0). Usage: python src/raman.py ILSdata.csv
W within-run R2, Lm largest level-mean R2, S level-mean R2 of the LOD-ranked feature, H rho of held-out batches.
"""
import sys
import itertools
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
from scipy.signal import savgol_filter
from config import OUT
from engine import D
CSV = sys.argv[1]
NP = 999
t0 = time.time()
d = pd.read_csv(CSV)
wn = np.array([int(c) for c in d.columns[9:]])
TR = [f'C{i}' for i in range(10)]
TE = [f'X{i}' for i in range(1, 6)]
gen = torch.Generator(D).manual_seed(20261224)
rg = np.random.default_rng(20261224)


def unit(c):
    c = torch.as_tensor(np.asarray(c, float), device=D)
    c = c - c.mean()
    return c / c.norm()


def features(Y):
    """Y: n x F intensities (double, cuda) -> n x M features and M"""
    F = Y.shape[1]
    i, j = torch.triu_indices(F, F, 1, device=D)
    ok = (Y > 0).all(0)[j]
    r = Y[:, i[ok]] / Y[:, j[ok]]
    return torch.cat((Y, r, Y[:, i] - Y[:, j]), 1)


def prep(X):
    Xc = X - X.mean(1, keepdim=True)
    return torch.nan_to_num(Xc / (Xc * Xc).sum((0, 1)).sqrt(), nan=0, posinf=0, neginf=0).float()


def perms(R, L, P, same=False):
    if same:
        a = torch.tensor(list(itertools.permutations(range(L))), device=D)
        return a[:, None].expand(-1, R, -1)
    i = torch.rand(P + 1, R, L, device=D, generator=gen).argsort(2)
    i[0] = torch.arange(L, device=D)
    return i


def pv(a, eps=1e-07):
    return float((1 + (a[1:] >= a[0] - eps).sum()) / len(a))


def within(U, z, idx, chunk=100):
    R, L, F = U.shape
    Z = z.float()[idx.argsort(2)].reshape(len(idx), R * L)
    V = U.reshape(R * L, F)
    return torch.cat([(w @ V).abs().amax(1) ** 2 / R for w in Z.split(chunk)]).cpu().numpy()


def fit(M, b1, b2, n, cz):
    mb = M.mean(1, keepdim=True)
    e = M - mb
    s = torch.einsum('plf,l->pf', e, cz)
    r2 = torch.nan_to_num(s ** 2 / (e * e).sum(1), nan=0)
    sd = ((b2 - b1 * b1 / n).clamp_min(0) / (n - 1)).sqrt()
    lod = torch.where(r2 >= 0.95, sd / s.abs(), torch.inf)
    v, k = lod.min(1)
    m, k2 = r2.max(1)
    k = torch.where(torch.isfinite(v), k, k2)
    return (k, r2.gather(1, k[:, None])[:, 0], m, s.gather(1, k[:, None])[:, 0], mb[:, 0].gather(1, k[:, None])[:, 0])


def spear(h, R, L):
    u = h.argsort(1).argsort(1).double()
    l = torch.arange(L, device=D).double().repeat(R).expand_as(u)
    u = u - u.mean(1, keepdim=True)
    l = l - l.mean(1, keepdim=True)
    return (u * l).sum(1) / (u.norm(dim=1) * l.norm(dim=1))


def level(X, c, idx, chunk=40):
    R, L, F = X.shape
    X = X.flatten(0, 1)
    X = torch.nan_to_num((X - X.mean(0)) / X.std(0), nan=0, posinf=0, neginf=0).float().reshape(R, L, F)
    c = torch.as_tensor(c, device=D, dtype=torch.float32)
    nc = (c - c.mean()).norm()
    cz = (c - c.mean()) / nc
    # b1, b2: per-run intercepts at zero concentration of the per-run fits
    o = [[], [], []]
    for w in idx.split(chunk):
        G = [X[r][w[:, r]] for r in range(R)]
        I = [g.mean(1) - torch.einsum('plf,l->pf', g, cz) / nc * c.mean() for g in G]
        S = sum(G)
        b1 = sum(I)
        b2 = sum((i * i for i in I))
        k, r2, m, _, _ = fit(S / R, b1, b2, R, cz)
        o[0].append(r2)
        o[1].append(m)
        H = []
        for r in range(R):
            k, _, _, s, mb = fit((S - G[r]) / (R - 1), b1 - I[r], b2 - I[r] ** 2, R - 1, cz)
            x = G[r].gather(2, k[:, None, None].expand(-1, L, 1))[:, :, 0]
            H.append((x - mb[:, None]) / (s / nc)[:, None] + c.mean())
        o[2].append(spear(torch.stack(H, 1).flatten(1), R, L))
    return [torch.cat(v).cpu().numpy() for v in o]


MS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def multi(Y, z, idx):
    R, L, F = Y.shape
    X = (Y - Y.mean(1, keepdim=True)).flatten(0, 1)
    nu = R * (L - 1)
    U = z[idx.argsort(2)].reshape(len(idx), R * L) / np.sqrt(R)
    X = torch.nan_to_num(X / ((X ** 2).sum(0) / nu).sqrt(), nan=0, posinf=0, neginf=0)
    b = (U @ X) ** 2
    a = b.sum(1)
    bs = b.sort(1, descending=True).values.cumsum(1)
    v = torch.stack([bs[:, m - 1] / (nu * m - bs[:, m - 1]) for m in MS if m <= F], 1)
    n = len(v)
    r = torch.stack([(v[:, None, j] <= v[None, :, j] + 1e-12).sum(1) for j in range(v.shape[1])], 1).double() / n
    return (a.cpu().numpy(), (-r.min(1).values).cpu().numpy())


snv = lambda x: (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
PRE = {'raw': lambda x: x, 'snv': snv, 'd1': lambda x: snv(savgol_filter(x, 7, 2, deriv=1, axis=-1))}


def q2(p, y):
    p, y = (np.concatenate(p), np.concatenate(y))
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


if __name__ == '__main__':
    A = []
    B = []
    C = []
    for (lab, meth), g in d.groupby(['labcode', 'method']):
        g = g.copy()
        X0 = g.iloc[:, 9:].to_numpy(float)
        keep = ~np.isnan(X0).any(0)
        w = wn[keep]
        med = lambda s, b: np.median(X0[((g['sample'] == s) & (g.batch == b)).to_numpy()][:, keep], 0) if ((g['sample'] == s) & (g.batch == b)).any() else None
        cell = {(s, b): med(s, b) for s in TR + TE for b in (1, 2, 3)}
        conc = g.groupby('sample').conc.agg(['min', 'max'])
        assert (conc['min'] == conc['max']).all()
        conc = conc['min']
        name = f'{lab} {meth}'
        for L in (4, 5, 6, 10):
            if any((cell[s, b] is None for s in TR[:L] for b in (1, 2, 3))):
                print('skipped', name, L)
                continue
            Y = np.array([[cell[s, b] for s in TR[:L]] for b in (1, 2, 3)])
            c = conc[TR[:L]].to_numpy()
            assert (np.diff(c) > 0).all()
            z = unit(c)
            T = torch.tensor(Y, device=D)
            X = features(T.flatten(0, 1))
            M = X.shape[1]
            X = X.reshape(3, L, M)
            idx = perms(3, L, NP)
            U = prep(X)
            a = within(U, z, idx)
            s, m, h = level(X, c, idx)
            r = dict(experiment=name, L=L, features=M, r2w=float(a[0]), r2w_crit=float(np.quantile(a[1:], 0.95)), level_max=float(m[0]), W=pv(a), Lm=pv(m), S=pv(s), H=pv(h, 1e-09))
            for k, f in PRE.items():
                x, v = multi(torch.tensor(f(Y), device=D), z, idx)
                r['ASCA_' + k] = pv(x, 1e-12 * abs(x[0]))
                r['VASCA_' + k] = pv(v, 1e-12)
            if L in (5, 6):
                r['W_shared'] = pv(within(U, z, perms(3, L, 0, True)))
            A.append(r)
            n = (3 * (L - 1) - 1) / 2
            pl = beta.ppf(0.95 ** (1 / 10000.0), 0.5, n)
            co = beta.isf(0.05 / M, 0.5, n)
            B.append(dict(experiment=name, L=L, level095=float((m[1:] >= 0.95).mean()), median_level_max=float(np.median(m[1:])), planning=float((a[1:] >= pl).mean()), conservative=float((a[1:] >= co).mean()), planning_value=float(pl), conservative_value=float(co)))
            del X, U
        if any((v is None for v in cell.values())):
            print('no prediction', name)
            continue
        allY = np.array([[cell[s, b] for s in TR + TE] for b in (1, 2, 3)])
        c = conc[TR].to_numpy()
        y = conc[TE].to_numpy()
        X = features(torch.tensor(allY, device=D).flatten(0, 1)).reshape(3, 15, -1)
        cz = torch.tensor(c - c.mean(), device=D)
        j = (w >= 715) & (w <= 750)
        ww = w[j]
        band = allY[:, :, j]
        line = band[..., :1] + (band[..., -1:] - band[..., :1]) * (ww - ww[0]) / (ww[-1] - ww[0])
        ar = torch.tensor(np.trapezoid(band - line, ww, axis=-1), device=D)
        P = {k: [] for k in ('usual', 'usual_blank', 'within', 'within_blank', 'band', 'band_blank')}
        ch = []

        def predict(x, tr, h, blank):
            x = x.cpu().numpy()
            x = x - x[:, :1] if blank else x
            s = ((x[tr][:, :10] - x[tr][:, :10].mean(1, keepdims=True)) * (c - c.mean())).sum() / (len(tr) * ((c - c.mean()) ** 2).sum())
            return (x[h, 10:] - x[tr][:, :10].mean()) / s + c.mean()
        for h in range(3):
            tr = [r for r in range(3) if r != h]
            V = X[tr][:, :10]
            sd = V.flatten(0, 1).std(0)
            V = (V - V.flatten(0, 1).mean(0)) / sd
            czn = cz / cz.norm()
            mm = V.mean(0)
            e = mm - mm.mean(0)
            s = czn @ e
            r2 = torch.nan_to_num(s ** 2 / (e * e).sum(0), nan=0)
            I = V.mean(1) - torch.einsum('rlf,l->rf', V, czn) / cz.norm() * c.mean()
            lod = torch.where(r2 >= 0.95, I.std(0) / s.abs(), torch.inf)
            k1 = int(lod.argmin()) if torch.isfinite(lod).any() else int(r2.argmax())
            U = prep(X[tr][:, :10]).double()
            k2 = int((torch.einsum('rlf,l->f', U, czn) ** 2).argmax())
            for nm, x in (('usual', X[:, :, k1]), ('within', X[:, :, k2]), ('band', ar)):
                P[nm].append(predict(x, tr, h, False))
                P[nm + '_blank'].append(predict(x, tr, h, True))
        C.append(dict(experiment=name, **{k: q2(v, [y] * 3) for k, v in P.items()}))
        del X
    A, B, C = map(pd.DataFrame, (A, B, C))
    A.to_csv(OUT / 'raman_tests.csv', index=False)
    B.to_csv(OUT / 'raman_chance.csv', index=False)
    C.to_csv(OUT / 'raman_prediction.csv', index=False)
    k = ['W', 'Lm', 'S', 'H'] + [a + '_' + p for a in ('ASCA', 'VASCA') for p in PRE] + ['W_shared']
    s = A.groupby('L')[k].agg(lambda v: (v.dropna() <= 0.05).mean() if v.notna().any() else np.nan)
    s.insert(0, 'n', A.groupby('L').size())
    print(s.round(3).T.to_string())
    print(B.drop(columns='experiment').groupby('L').agg(['mean', 'min', 'max']).round(3).T.to_string())
    print('median Q2', C.drop(columns='experiment').median().round(2).to_dict(), '\nshare>0.5', (C.drop(columns='experiment') > 0.5).mean().round(3).to_dict(), len(C))
    print(round(time.time() - t0), 's')
