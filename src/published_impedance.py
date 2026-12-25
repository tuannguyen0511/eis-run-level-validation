"""Within-run test on published impedance spectra from another laboratory (salts as positive, glucose as negative control).
Usage: python src/published_impedance.py PART [PART ...]     needs data/external_spectra.npz (read_cambridge.py)
AB tests; C chance level of the level-mean R2; D, D2 error rate of the planning value; E prediction of a held-out channel;
H error rate if channels that share solutions are counted as independent runs.
"""
import sys
import time
import itertools
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
import design_simulations as K
from config import DATA, OUT
PARTS = sys.argv[1:] if __name__ == '__main__' else []
S, D, T = (K.S, K.D, K.T)
O = OUT / 'published_impedance'
O.mkdir(exist_ok=True)
dd = torch.float64
NF = S.engine.NF
NP = 9999
rng = np.random.default_rng(20261224)
G = lambda s: torch.Generator(D).manual_seed(2026122400 + s)
unit = K.unit
ten = K.ten
q = np.load(DATA / 'external_spectra.npz', allow_pickle=False)
pick = np.round(np.linspace(1, 2046, 250)).astype(int)
f = q['f'][pick]


def cells(k, sel):
    """median of the injections; returns 500-vector and mean time of the cell"""
    j = np.flatnonzero(sel)
    assert 2 <= len(j) <= 3
    return (np.r_[np.median(q[k + '_logz'][j][:, pick], 0), np.median(q[k + '_ph'][j][:, pick], 0)], q[k + '_t'][j].mean())


SC = np.array([0.5, 1, 1.5, 2, 2.5])
GC = np.array([0, 50, 100, 150.0])


def series(k, levels, get):
    r = [cells(k, get(c)) for c in levels]
    return (np.array([x for x, _ in r]), np.argsort(np.argsort([t for _, t in r])).astype(float))


salt = {}
for s in (0, 1):
    salt[s] = [series('a', SC, lambda c: (q['a_x'] == s) & (q['a_y'] == c) & (q['a_e'] == e)) for e in range(3)]
glu = {(c, e): series('b', GC, lambda g: (q['b_x'] == c) & (q['b_y'] == g) & (q['b_e'] == e)) for c in (0, 4, 8, 12) for e in range(3) if not (c == 12 and e == 0)}


def stack(rs):
    return (ten(np.array([x for x, _ in rs]), dd), np.array([p for _, p in rs]))


GK = [k for k in glu if k[0] > 0]
YG, PG = stack([glu[k] for k in GK])
YS = {s: stack(salt[s]) for s in (0, 1)}
two = lambda c, lg: ten(np.stack([unit(c), unit(lg)]))
ZS = two(SC, np.log10(SC))
ZG = two(GC, np.log10(1 + GC))


def feat(Y, grp=None):
    """within-run centred candidates, every series (grp) scaled to the same sum of squares; one series = fast.prep"""
    X = S.feats(Y)
    R = len(X)
    X = X - X.mean(1, keepdim=True)
    g = np.zeros(R, int) if grp is None else np.unique(grp, return_inverse=True)[1]
    for i in range(g.max() + 1):
        m = torch.as_tensor(np.flatnonzero(g == i), device=D)
        X[m] = X[m] / (X[m] ** 2).sum((0, 1)).sqrt() * (len(m) / R) ** 0.5
    return torch.nan_to_num(X, nan=0, posinf=0, neginf=0).float().flatten(0, 1)
# refill noise: deviations of single injections from the cell mean, salt set


DEV = []
for a in (0, 1):
    for c in SC:
        for e in range(3):
            j = np.flatnonzero((q['a_x'] == a) & (q['a_y'] == c) & (q['a_e'] == e))
            v = np.c_[q['a_logz'][j][:, pick], q['a_ph'][j][:, pick]]
            DEV.append(v - v.mean(0))
DEV = ten(np.array(DEV), dd)
j = np.flatnonzero((q['a_x'] == 0) & (q['a_y'] == 1.5))
ms = lambda v: np.convolve(np.pad(v, 12, mode='edge'), np.ones(25) / 25, 'valid')[pick]
BASE = np.r_[ms(q['a_logz'][j].mean(0)), ms(q['a_ph'][j].mean(0))]


def refill(R, n, g):
    i = torch.randint(len(DEV), (R * n,), device=D, generator=g)
    a = torch.randn(R * n, 3, device=D, dtype=dd, generator=g)
    return ten(BASE, dd) + (torch.einsum('dk,dkf->df', a, DEV[i]) / 2 ** 0.5).reshape(R, n, 500)


def stat(U, R, Z, idx, chunk=400):
    """largest within-run R2 for every relabelling and scale; idx: labellings x runs x levels"""
    o = []
    for w in idx.split(chunk):
        o.append(torch.stack([(z[w].reshape(len(w), -1) @ U).abs().amax(1) ** 2 / R for z in Z], 1))
    return torch.cat(o).cpu().numpy()


def best(U, R, z):
    v = (z.repeat(R) @ U) ** 2 / R
    return (int(v.argmax()), float(v.max()))


I, J = np.triu_indices(1500, 1)
same = I // 250 == J // 250
QN = ['|Z|', 'Re Z', 'Im Z', 'G', 'B', 'phase']
nm = lambda a: f'{QN[a // 250]} at {f[a % 250] / 1000000.0:.3g} MHz'


def name(k):
    if k < 1500:
        return nm(k)
    k -= 1500
    if k < len(I):
        return nm(I[k]) + ' / ' + nm(J[k])
    k -= len(I)
    return nm(I[same][k]) + ' - ' + nm(J[same][k])


def allperm(n, blocks):
    """every relabelling: product of the permutations of each block"""
    p = np.array(list(itertools.permutations(range(n))))
    g = np.stack([v.ravel() for v in np.meshgrid(*[np.arange(len(p))] * blocks, indexing='ij')], 1)
    return torch.as_tensor(p[g], device=D)


def first(a):
    """true labelling first"""
    i = int((a == torch.arange(a.shape[2], device=D)).all(2).all(1).nonzero()[0])
    return torch.cat([a[i:i + 1], a[:i], a[i + 1:]])


def test(Y, Z, idx, lab, grp=None):
    R, n, _ = Y.shape
    U = feat(Y, grp)
    a = stat(U, R, Z, idx)
    m = a.max(1)
    r = dict(test=lab, runs=R, levels=n, r2_linear=a[0, 0], r2_log=a[0, 1], r2_two=m[0], crit95_two=np.quantile(m[1:], 0.95), p_two=T.pval(m), p_linear=T.pval(a[:, 0]), relabellings=len(idx) - 1)
    k, _ = best(U, R, Z[int(a[0].argmax())])
    r['feature'] = name(k)
    r['index'] = k
    sl = (U[:, k].reshape(R, n) * Z[int(a[0].argmax())]).sum(1).cpu().numpy()
    r['runs_same_sign'] = int(max((sl > 0).sum(), (sl < 0).sum()))
    return r


def adjusted(Y, P, Z, lab, seed):
    """linear effect of the position removed in every run; random rotations inside the remaining space"""
    R, n, _ = Y.shape
    X = S.feats(Y)
    Xc = X - X.mean(1, keepdim=True)
    B = []
    for p in P:
        B.append(torch.linalg.qr(ten(np.c_[np.ones(n), p - p.mean()], dd), mode='complete')[0][:, 2:])
    B = torch.stack(B)
    V = torch.einsum('rls,rlf->rsf', B, Xc)
    ss = (V * V).sum((0, 1)).sqrt()
    V = torch.nan_to_num(V / ss, nan=0, posinf=0, neginf=0).float().flatten(0, 1)
    ob = []
    zs = []
    for z in Z:
        v = torch.einsum('rls,l->rs', B, z.double())
        v = v / v.norm()
        zs.append(v)
        ob.append(float((v.float().flatten() @ V).abs().max() ** 2))
    g = G(seed)
    m = []
    for _ in range(20):
        w = torch.randn(500, R, n - 2, n - 2, device=D, dtype=torch.float32, generator=g)
        Qr, Rr = torch.linalg.qr(w)
        Qr = Qr * torch.diagonal(Rr, dim1=-2, dim2=-1).sign()[..., None, :]
        m.append(torch.stack([(torch.einsum('prst,rt->prs', Qr, v.float()).reshape(500, -1) @ V).abs().amax(1) ** 2 for v in zs], 1).amax(1))
    m = torch.cat(m)[:NP].cpu().numpy()
    sh = [float(((B.transpose(1, 2) @ z.double()) ** 2).sum() / R) for z in Z]
    return dict(test=lab, runs=R, levels=n, r2_linear=ob[0], r2_log=ob[1], r2_two=max(ob), crit95_two=np.quantile(m, 0.95), p_two=(1 + (m >= max(ob) - 1e-07).sum()) / (NP + 1), relabellings=NP, label_left_linear=sh[0], label_left_log=sh[1])


def tab(L, R, m=10000):
    return beta.ppf(0.95 ** (1 / m), 0.5, (R * (L - 1) - 1) / 2)


def evaluate(X, c, idx, chunk=20, nested=True):
    """engine.evaluate for any number of levels (same rule: level-mean R2 >= 0.95, smallest detection limit)"""
    R, L, _ = X.shape
    c = ten(c)
    nc = (c - c.mean()).norm()
    cz = (c - c.mean()) / nc
    o = {k: [] for k in ('sel', 'R2', 'R2max', 'n95', 'rho', 'Q2', 'pred')}
    fit = S.engine._fit
    for w in idx.split(chunk):
        s0 = 0
        b1 = 0
        b2 = 0
        for r in range(R):
            g = X[r][w[:, r]]
            s0 = s0 + g
            b1 = b1 + g[:, 0]
            b2 = b2 + g[:, 0] ** 2
        s, r2, m, _, _, fl = fit(s0 / R, b1, b2, R, cz)
        o['sel'].append(s)
        o['R2'].append(r2)
        o['R2max'].append(m)
        o['n95'].append((fl >= 0.95).sum(1))
        del fl
        if nested:
            H = []
            for r in range(R):
                g = X[r][w[:, r]]
                s, _, _, sxy, mb, _ = fit((s0 - g) / (R - 1), b1 - g[:, 0], b2 - g[:, 0] ** 2, R - 1, cz)
                x = g.gather(2, s[:, None, None].expand(-1, L, 1))[:, :, 0]
                H.append((x - mb[:, None]) / (sxy / nc)[:, None] + c.mean())
            h = torch.stack(H, 1).double()
            cc = c.double().expand_as(h)
            y = cc[:, :, 1:]
            o['pred'].append(h)
            o['Q2'].append(1 - ((h[:, :, 1:] - y) ** 2).sum((1, 2)) / ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2)))
            rk = lambda v: v.flatten(1).argsort(1).argsort(1).double()
            u = rk(h)
            lv = torch.arange(L, device=D).double().repeat(R).expand_as(u)
            u = u - u.mean(1, keepdim=True)
            l = lv - lv.mean(1, keepdim=True)
            o['rho'].append((u * l).sum(1) / (u.norm(dim=1) * l.norm(dim=1)))
    return {k: torch.cat(v).cpu().numpy() for k, v in o.items() if v}


std = lambda Y: S.engine.standardise(S.feats(Y).flatten(0, 1)).reshape(Y.shape[0], Y.shape[1], -1)
t0 = time.time()
if 'AB' in PARTS:
    r = []
    for s, l in ((0, 'NaCl'), (1, 'Na lactate')):
        Y, P = YS[s]
        r.append(test(Y, ZS, K.relabel(3, 5, G(s), NP), f'A {l}, channels as runs'))
        r.append(adjusted(Y, P, ZS, f'A {l}, adjusted for position', 10 + s))
    Y = torch.cat([YS[0][0], YS[1][0]])
    a = first(allperm(5, 2))
    r.append(test(Y, ZS, a.repeat_interleave(3, 1), 'A both salts, strict', [0, 0, 0, 1, 1, 1]))
    sl = [k[0] for k in GK]
    a = first(allperm(4, 3))
    m = torch.tensor([(4, 8, 12).index(c) for c in sl], device=D)
    r.append(test(YG, ZG, a[:, m], 'B glucose, three salt levels, strict (primary)', sl))
    r.append(test(YG, ZG, K.relabel(8, 4, G(20), NP), 'B glucose, three salt levels, electrodes as runs', sl))
    for c in (4, 8, 12):
        ix = [i for i, k in enumerate(GK) if k[0] == c]
        r.append(test(YG[ix], ZG, K.relabel(len(ix), 4, G(22 + c), NP), f'B glucose at {c} mM NaCl, electrodes as runs'))
    r = pd.DataFrame(r)
    r.to_csv(O / 'AB_tests.csv', index=False)
    pd.set_option('display.width', 260)
    pd.set_option('display.max_colwidth', 70)
    print(r.drop(columns=['index']).round(4).to_string())
    k = int(np.argmin(abs(f - 100000.0)))
    print('salts, |Z| at 100 kHz, change from 0.5 to 2.5 mM (%):', [round(float(100 * (10 ** (v[4, k] - v[0, k]) - 1)), 1) for s in (0, 1) for v in YS[s][0]])
if 'C' in PARTS:
    r = []
    for l, Y, c in (('NaCl', YS[0][0], SC), ('Na lactate', YS[1][0], SC), ('glucose, 4 mM NaCl', YG[[i for i, k in enumerate(GK) if k[0] == 4]], GC), ('glucose, 8 mM NaCl', YG[[i for i, k in enumerate(GK) if k[0] == 8]], GC)):
        R, n, _ = Y.shape
        e = evaluate(std(Y), c, K.relabel(R, n, G(40 + len(r)), 999), chunk=50, nested=False)
        m = e['R2max']
        h = e['n95']
        r.append(dict(data=l, runs=R, levels=n, R2max_true=m[0], R2max_relabelled_median=np.median(m[1:]), R2max_relabelled_5pct=np.quantile(m[1:], 0.05), share_relabelled_above_095=(m[1:] >= 0.95).mean(), n95_true=int(h[0]), n95_relabelled_median=int(np.median(h[1:])), p_level_mean=T.pval(m, 1e-06)))
    r = pd.DataFrame(r)
    r.to_csv(O / 'C_chance.csv', index=False)
    print(r.round(5).to_string())
if 'D' in PARTS:
    r = []

    def add(l, Y, Z, n, R, N, g, grp=None, each=False):
        """N data sets without a relation: relabelled spectra (new subset of runs every 50) or, if Y is None, simulated refill noise"""
        v = []
        for _ in range(N // 50 if Y is not None else N):
            if Y is None:
                U = feat(refill(R, n, g))
                v.append(stat(U, R, Z, torch.arange(n, device=D).expand(1, R, n)))
            else:
                o = torch.randperm(len(Y), device=D, generator=g)[:R]
                o = o.sort().values
                w = o.cpu().numpy() if each else None if grp is None else np.array(grp)[o.cpu().numpy()]
                U = feat(Y[o], w)
                v.append(stat(U, R, Z, K.relabel(R, n, g, 50)[1:]))
            del U
        v = np.concatenate(v)
        c = tab(n, R)
        r.append(dict(data=l, levels=n, runs=R, sets=len(v), table=c, crit95_linear=np.quantile(v[:, 0], 0.95), error_linear=(v[:, 0] >= c).mean(), crit95_two=np.quantile(v.max(1), 0.95), error_two=(v.max(1) >= c).mean()))
    for s, l in ((0, 'NaCl'), (1, 'Na lactate')):
        add(l, YS[s][0], ZS, 5, 3, 2000, G(50 + s))
    add('both salts', torch.cat([YS[0][0], YS[1][0]]), ZS, 5, 6, 2000, G(52), [0, 0, 0, 1, 1, 1])
    for c in (4, 8):
        add(f'glucose at {c} mM NaCl', YG[[i for i, k in enumerate(GK) if k[0] == c]], ZG, 4, 3, 2000, G(53 + c))
    add('glucose, three salt levels', YG, ZG, 4, 8, 2000, G(54), [k[0] for k in GK])
    for R in (3, 5, 8):
        add('simulated refill noise', None, ten(np.stack([unit(K.C6), unit(np.log10(1 + K.C6))])), 6, R, 2000, G(70 + R))
    # repeated injections as three "levels": cells with three injections, 4-12 mM NaCl and both salts
    rep = []
    for k in 'ab':
        key = np.c_[q[k + '_x'], q[k + '_y'], q[k + '_e']]
        for u in np.unique(key, axis=0):
            j = np.flatnonzero((key == u).all(1))
            j = j[np.argsort(q[k + '_t'][j])]
            if len(j) == 3 and (k == 'a' or u[0] > 0):
                rep.append(np.c_[q[k + '_logz'][j][:, pick], q[k + '_ph'][j][:, pick]])
    YR = ten(np.array(rep), dd)
    c3 = np.arange(3.0)
    Z3 = two(c3, np.log10(1 + c3))
    print(len(YR), 'cells with three injections')
    for R in (5, 8, 12, 20):
        add('repeated injections', YR, Z3, 3, R, 2000, G(60 + R), each=True)
    r = pd.DataFrame(r)
    r.to_csv(O / 'D_table.csv', index=False)
    print(r.round(4).to_string())
if 'D2' in PARTS:
    r = []
    for L in (4, 5, 6, 8, 10):
        for R in (3, 5, 8):
            g = G(100 * L + R)
            c = np.linspace(0, 1, L) if L != 6 else K.C6 / 100
            Z = two(c, np.log10(1 + 100 * c))
            v = []
            for _ in range(400):
                Y = K.noise('N3', R, L, g)
                U = feat(Y)
                v.append(stat(U, R, Z, torch.arange(L, device=D).expand(1, R, L)))
                del U
            v = np.concatenate(v)
            t = tab(L, R)
            r.append(dict(noise='N3', levels=L, runs=R, sets=len(v), table=t, error_linear=(v[:, 0] >= t).mean(), error_two=(v.max(1) >= t).mean()))
    r = pd.DataFrame(r)
    r.to_csv(O / 'D2_two_scales.csv', index=False)
    print(r.round(4).to_string())
    print('pooled', r[['error_linear', 'error_two']].mean().round(4).to_dict())


def loro(Y, c):
    """three procedures, one run left out; Q2 over the levels above the lowest one"""
    R, n, _ = Y.shape
    X = S.feats(Y)
    c = ten(c, dd)
    cz = c - c.mean()
    zz = (cz ** 2).sum()
    o = []
    e = evaluate(S.engine.standardise(X.flatten(0, 1)).reshape(R, n, -1), c.cpu().numpy(), torch.arange(n, device=D).expand(1, R, n))['pred'][0]
    y = c[1:].cpu().numpy()
    q2 = lambda p: 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    for h in range(R):
        A = X[[i for i in range(R) if i != h]]
        Ac = A - A.mean(1, keepdim=True)
        b = torch.einsum('rlf,l->f', Ac, cz)
        k = int(torch.nan_to_num(b.abs() / (Ac ** 2).sum((0, 1)).sqrt(), nan=0, posinf=0).argmax())
        bk = b[k] / (len(A) * zz)
        x = X[h][:, k]
        o.append(dict(run=h, old_rule=q2(e[h][1:]), within_run=q2(((x[1:] - A[:, :, k].mean()) / bk + c.mean()).cpu().numpy()), within_run_own_lowest=q2(((x[1:] - x[0]) / bk + c[0]).cpu().numpy()), feature=name(k)))
    return o


if 'E' in PARTS:
    r = []
    for s, l in ((0, 'NaCl'), (1, 'Na lactate')):
        r += [dict(data=l, **v) for v in loro(YS[s][0], SC)]
    for c in (4, 8):
        ix = [i for i, k in enumerate(GK) if k[0] == c]
        r += [dict(data=f'glucose, {c} mM NaCl', **v) for v in loro(YG[ix], GC)]
    r = pd.DataFrame(r)
    r.to_csv(O / 'E_prediction.csv', index=False)
    pd.set_option('display.width', 260)
    pd.set_option('display.max_colwidth', 60)
    print(r.round(3).to_string())
    r['set'] = np.where(r.data.isin(['NaCl', 'Na lactate']), 'salts', 'glucose')
    print(r.groupby('set')[['old_rule', 'within_run', 'within_run_own_lowest']].median().round(3).to_string())
if 'H' in PARTS:
    # solutions relabelled at random, the same way for all electrodes of a series: how often does the test report a relation if electrodes are counted as independent runs?
    r = []
    NH = 300

    def series_sets(l, Y, Z, grp, N, g):
        R, n, _ = Y.shape
        gi = torch.as_tensor(np.unique(grp, return_inverse=True)[1], device=D)
        G_ = int(gi.max()) + 1
        U = feat(Y, grp if G_ > 1 else None)
        p = []
        for _ in range(N):
            w = torch.rand(G_, n, device=D, generator=g).argsort(1)[gi]
            i = K.relabel(R, n, g, 399)
            i[0] = w
            v = dict(electrodes_as_runs=T.pval(stat(U, R, Z, i).max(1)))
            u = K.relabel(R, n, g, 399)
            v['independent_shuffle'] = T.pval(stat(U, R, Z, torch.cat([torch.rand(1, R, n, device=D, generator=g).argsort(2), u[1:]])).max(1))
            if G_ > 1:
                j = torch.rand(400, G_, n, device=D, generator=g).argsort(2)[:, gi]
                j[0] = w
                v['strict'] = T.pval(stat(U, R, Z, j).max(1))
            p.append(v)
        p = pd.DataFrame(p)
        r.append(dict(data=l, series=G_, runs=R, levels=n, sets=N, **{k: (p[k] <= 0.05).mean() for k in p}))
    for a, l in ((0, 'NaCl'), (1, 'Na lactate')):
        series_sets(l, YS[a][0], ZS, [0] * 3, NH, G(200 + a))
    series_sets('both salts', torch.cat([YS[0][0], YS[1][0]]), ZS, [0, 0, 0, 1, 1, 1], NH, G(202))
    for c in (4, 8):
        series_sets(f'glucose at {c} mM NaCl', YG[[i for i, k in enumerate(GK) if k[0] == c]], ZG, [0] * 3, NH, G(203 + c))
    series_sets('glucose, three salt levels', YG, ZG, [k[0] for k in GK], NH, G(204))
    r = pd.DataFrame(r)
    r.to_csv(O / 'H_shared_solutions.csv', index=False)
    print(r.round(3).to_string())
