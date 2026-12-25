"""The LOD-ranked search over all 1,312,500 candidate features, repeated for every relabelling, with runs held out.
The first row of the output is the true labelling.
"""
import numpy as np
import torch
D = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NF = 1312500


def pairs():
    a, b = np.triu_indices(1500, 1)
    m = a // 250 == b // 250
    t = lambda v: torch.as_tensor(v, device=D)
    return (t(a), t(b), t(a[m]), t(b[m]))


A_, B_, C_, E_ = pairs()


def features(ch):  # ch: droplets x 1500 (float64)
    return torch.cat((ch, ch[:, A_] / ch[:, B_], ch[:, C_] - ch[:, E_]), 1)


def standardise(X):
    X = X - X.mean(0)
    return torch.nan_to_num(X / X.std(0), nan=0, posinf=0, neginf=0).float()


def permutations(R, P, gen):  # P+1 x R x 6; first row identity
    i = torch.rand(P + 1, R, 6, device=D, generator=gen).argsort(2)
    i[0] = torch.arange(6, device=D)
    return i


def _fit(M, b1, b2, n, cz):
    mb = M.mean(1, keepdim=True)
    d = M - mb
    sxy = torch.einsum('plf,l->pf', d, cz)
    r2 = torch.nan_to_num(sxy ** 2 / (d * d).sum(1), nan=0)
    sd = ((b2 - b1 * b1 / n).clamp_min(0) / (n - 1)).sqrt()
    lod = torch.where(r2 >= 0.95, sd / sxy.abs(), torch.inf)
    v, s = lod.min(1)
    m, k = r2.max(1)
    s = torch.where(torch.isfinite(v), s, k)
    q = s[:, None]
    return (s, r2.gather(1, q)[:, 0], m, sxy.gather(1, q)[:, 0], mb[:, 0].gather(1, q)[:, 0], r2)


def evaluate(X, c, idx, chunk=50, prefix=None, nested=True):
    """X: R x 6 x F float32; c: 6 levels; returns dict of arrays with one entry per labelling."""
    R = X.shape[0]
    c = torch.as_tensor(c, dtype=torch.float32, device=D)
    nc = (c - c.mean()).norm()
    cz = (c - c.mean()) / nc
    o = {k: [] for k in ('sel', 'R2', 'R2max', 'rho', 'Q2', 'pre')}
    for w in idx.split(chunk):
        S = 0
        b1 = 0
        b2 = 0
        for r in range(R):
            g = X[r][w[:, r]]
            S = S + g
            b1 = b1 + g[:, 0]
            b2 = b2 + g[:, 0] ** 2
        s, r2, m, _, _, full = _fit(S / R, b1, b2, R, cz)
        o['sel'].append(s)
        o['R2'].append(r2)
        o['R2max'].append(m)
        if prefix:
            o['pre'].append(torch.stack([full[:, :k].amax(1) for k in prefix], 1))
        del full
        if nested:
            H = []
            for r in range(R):
                g = X[r][w[:, r]]
                s, _, _, sxy, mb, _ = _fit((S - g) / (R - 1), b1 - g[:, 0], b2 - g[:, 0] ** 2, R - 1, cz)
                x = g.gather(2, s[:, None, None].expand(-1, 6, 1))[:, :, 0]
                b = (sxy / nc)[:, None]
                H.append((x - mb[:, None]) / b + c.mean())
            h = torch.stack(H, 1).double()
            cc = c.double().expand_as(h)
            nz = c > 0
            y = cc[:, :, nz]
            o['Q2'].append(1 - ((h[:, :, nz] - y) ** 2).sum((1, 2)) / ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2)))
            rk = lambda v: v.flatten(1).argsort(1).argsort(1).double()
            u = rk(h)
            lv = torch.arange(6, device=D).double().repeat(R).expand_as(u)
            u = u - u.mean(1, keepdim=True)
            l = lv - lv.mean(1, keepdim=True)
            o['rho'].append((u * l).sum(1) / (u.norm(dim=1) * l.norm(dim=1)))
    return {k: torch.cat(v).cpu().numpy() for k, v in o.items() if v}
