"""Noise models and multivariate tests.
Noise models: N1 empirical, N3 smooth, N4 measured (droplets with their order shuffled inside each run); N2 is N1 with 10% of
independent noise. Tests: ASCA, VASCA, regularised Hotelling (RHT with the covariance of the data at hand, EXT with that of
other runs), PLS with runs held out. "_A" combines several settings; the smallest p is calibrated inside the permutation.
"""
import model as P
import within_run_stats as T
import numpy as np
import torch
import engine
A = P
D = engine.D
t = lambda v: torch.as_tensor(np.asarray(v), device=D, dtype=torch.float64)
C = A.C
z = T.unit(C)
zd = z.double()
EF = {k: t(v) for k, v in P.E.items()}
mu, Db, Dw = (t(A.mu), t(A.Db), t(A.Dw))
sd = np.sqrt((P.RES ** 2).sum(0) / 60)
runs = P.runs
REAL = t(np.array([P.Y[P.key == r] for r in runs]))  # 12 x 6 x 500 real droplet spectra
lf = np.log10(P.f)
lag = np.abs(lf[:, None] - lf[None])
Zr = np.zeros((250, 250))
sm = np.exp(-0.5 * (lag / 0.4) ** 2)
SM = np.block([[sm, Zr], [Zr, sm]])
Sw = P.RES.T @ P.RES / 60
dg = np.diag(sd)
SIG = {'N1': Sw, 'N2': (1 - 0.1028) * Sw + 0.1028 * np.diag(sd ** 2), 'N3': 0.99 * Sw + 0.01 * dg @ SM @ dg + 0.0135 ** 2 * np.diag(sd ** 2)}
FAC = {k: t(np.linalg.eigh(v)[1] * np.sqrt(np.clip(np.linalg.eigh(v)[0], 0, None))) for k, v in SIG.items()}
LAM = (1.0, 0.1, 0.01, 0.001, 0.0001)
MS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def noise(nm, R, gen, ext=8):
    """returns R x 6 x 500 spectra and external clutter droplets (within-run centred)"""
    if nm == 'N4':
        o = torch.randperm(12, device=D, generator=gen)
        ix = torch.rand(12, 6, device=D, generator=gen).argsort(1)
        Y = REAL[o[:, None], ix]
        x = Y[R:]
        return (Y[:R], (x - x.mean(1, keepdim=True)).flatten(0, 1), len(x) * 5)
    F = FAC[nm]
    a = torch.randn(R, 1, Db.shape[0], device=D, dtype=torch.float64, generator=gen) @ Db
    b = torch.randn(R + ext, 6, F.shape[1], device=D, dtype=torch.float64, generator=gen) @ F.T
    x = b[R:]
    return (mu + a + b[:R], (x - x.mean(1, keepdim=True)).flatten(0, 1), ext * 5)


def feats(Y):
    s = Y.reshape(-1, 500)
    l, p = (s[:, :250], s[:, 250:])
    m = 10 ** l
    h = torch.deg2rad(p)
    co, si = (torch.cos(h), torch.sin(h))
    return engine.features(torch.cat((m, m * co, m * si, co / m, -si / m, p), 1)).reshape(Y.shape[0], Y.shape[1], -1)


def minp(S):  # S: labellings x variants, larger is stronger; calibrated minimum p
    n = len(S)
    r = torch.stack([(S[:, None, j] <= S[None, :, j] + 1e-12).sum(1) for j in range(S.shape[1])], 1).double() / n
    return -r.min(1).values


def spear(h, R, L):
    u = h.argsort(1).argsort(1).double()
    lv = torch.arange(L, device=D).double().repeat(R).expand_as(u)
    u = u - u.mean(1, keepdim=True)
    l = lv - lv.mean(1, keepdim=True)
    return (u * l).sum(1) / (u.norm(dim=1) * l.norm(dim=1))


def pls(K, U, R, L):
    """two-component PLS, one run held out; U: labellings x n (centred within run)"""
    h = torch.empty_like(U)
    for r in range(R):
        te = torch.arange(r * L, r * L + L, device=D)
        tr = torch.tensor([i for i in range(R * L) if i // L != r], device=D)
        Kt = K[tr][:, tr]
        y = U[:, tr].T
        t1 = Kt @ y
        t1 = t1 / t1.norm(dim=0)
        y1 = y - t1 * (t1 * y).sum(0)
        k = Kt @ y1
        t2 = k - t1 * (t1 * k).sum(0)
        t2 = t2 / t2.norm(dim=0)
        TT = torch.stack((t1, t2), 0)
        UU = torch.stack((y, y1), 0)
        M = torch.einsum('amp,mn,bnp->pab', TT, Kt, UU)
        q = torch.einsum('amp,mp->pa', TT, y)
        w = torch.linalg.solve(M, q)
        h[:, te] = torch.einsum('tn,bnp,pb->pt', K[te][:, tr], UU, w)
    return spear(h, R, L)


def multi(Y, ext, ne, idx):
    R, L, _ = Y.shape
    X = (Y - Y.mean(1, keepdim=True)).flatten(0, 1)
    nu = R * (L - 1)
    U = zd[T.inverse(idx)].reshape(len(idx), R * L) / np.sqrt(R)
    out = {}
    s = ((X ** 2).sum(0) / nu).sqrt()
    Xs = X / s
    q = lambda K: (U @ K * U).sum(1)
    ev, V = torch.linalg.eigh(Xs @ Xs.T / nu)
    ev = ev.clamp_min(0)
    out['ASCA'] = q(Xs @ Xs.T)
    # (C+lam I)^-1 in the span of the droplets: Xs (C+lam)^-1 Xs' = nu * V diag(ev/(ev+lam)) V'
    rh = torch.stack([q(V * (nu * ev / (ev + l)) @ V.T) for l in LAM], 1)
    for j, l in enumerate(LAM):
        out[f'RHT{l:g}'] = rh[:, j]
    out['RHT_A'] = minp(rh)
    se = ((ext ** 2).sum(0) / ne).sqrt()
    E = ext / se
    Xe = X / se
    Ue, Se, Ve = torch.linalg.svd(E / np.sqrt(ne), full_matrices=False)
    Pj = Xe @ Ve.T
    rs = Xe @ Xe.T - Pj @ Pj.T
    ex = torch.stack([q(Pj / (Se ** 2 + l) @ Pj.T + rs / l) for l in LAM], 1)
    for j, l in enumerate(LAM):
        out[f'EXT{l:g}'] = ex[:, j]
    out['EXT_A'] = minp(ex)
    b = (U @ Xs) ** 2
    F = b / (nu - b) * (nu - 1)
    o = F.argsort(1, descending=True)
    bs = b.gather(1, o).cumsum(1)
    v = torch.stack([bs[:, m - 1] / (nu * m - bs[:, m - 1]) for m in MS], 1)
    out['VASCA'] = minp(v)
    out['T1_channel'] = b.max(1).values
    out['PLS'] = pls(Xs @ Xs.T, U, R, L)
    return out


def seed_of(nm, sh, g, R):
    return 20261225 * 10 + ['N1', 'N2', 'N3', 'N4'].index(nm) * 100000 + list(P.E).index(sh) * 10000 + int(g * 10) * 100 + R
