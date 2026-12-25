"""Simulations for the design of an experiment.
Usage: python src/design_simulations.py PART [pilot]
A shape of the response and two concentration scales; B number of levels, replicates and runs; C slopes that differ between runs;
D order of the levels under drift; E smallest change found with 80% power; F order under drift with two scales.
"pilot" runs four data sets per condition.
"""
import sys
import time
import zlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
import fast
import noise_and_tests as S
import within_run_stats as T
from config import OUT
PART = sys.argv[1] if __name__ == '__main__' else ''
TAG = sys.argv[2] if __name__ == '__main__' and len(sys.argv) > 2 else 'main'
D = S.D
NF = S.engine.NF
PILOT = TAG != 'main'
O = OUT / ('design_pilot' if PILOT else 'design')
O.mkdir(exist_ok=True)


def unit(v):
    v = np.asarray(v, float)
    v = v - v.mean()
    return v / np.linalg.norm(v)


ten = lambda v, d=torch.float32: torch.as_tensor(np.asarray(v), device=D, dtype=d)
C6 = np.array([0, 1, 10, 30, 50, 100.0])
RESP = dict(linear=C6 / 100, log=np.log10(1 + C6) / np.log10(101), saturating=1.1 * C6 / (C6 + 10), late=(C6 / 100) ** 2)
KG = np.unique(np.round(np.logspace(0, np.log10(NF), 400)).astype(int))
KI = torch.as_tensor(KG - 1, device=D)


def noise(nm, R, n, gen):
    """R x n x 500 spectra; N4: measured droplets, order inside each run shuffled"""
    if nm == 'N4':
        assert n == 6
        o = torch.randperm(12, device=D, generator=gen)[:R]
        ix = torch.rand(R, 6, device=D, generator=gen).argsort(1)
        return S.REAL[o[:, None], ix]
    F = S.FAC[nm]
    a = torch.randn(R, 1, S.Db.shape[0], device=D, dtype=torch.float64, generator=gen) @ S.Db
    return S.mu + a + torch.randn(R, n, F.shape[1], device=D, dtype=torch.float64, generator=gen) @ F.T


def relabel(R, n, gen, P=199):
    i = torch.rand(P + 1, R, n, device=D, generator=gen).argsort(2)
    i[0] = torch.arange(n, device=D)
    return i


def spectra_stats(U, R, n, lev, Z, idx):
    """U: droplets x features, centred within runs, unit sum of squares. lev: level of each droplet slot. Z: contrasts x levels, unit norm.
    Returns per labelling: T1 for every contrast, ANY (level sum of squares), level-mean R2 for the first contrast; and the observed r2 of the first contrast
    """
    L = int(lev.max()) + 1
    K = n // L
    o = []
    ch = max(1, 240 // L)
    ob = None
    for w in lev[idx].split(ch):
        p = len(w)
        H = torch.nn.functional.one_hot(w, L).float().permute(0, 3, 1, 2).reshape(p * L, R * n)
        M = (H @ U).reshape(p, L, -1)
        a = torch.einsum('kl,plf->pkf', Z, M) ** 2 / (R * K)
        y = (M * M).sum(1) / (R * K)
        if ob is None:
            ob = a[0, 0].clone()
        o.append(torch.cat([a.amax(2), y.amax(1)[:, None], torch.nan_to_num(a[:, 0] / y, nan=0, posinf=0).amax(1)[:, None]], 1))
        del M, a, y
    return (torch.cat(o).cpu().numpy(), ob)


def corrected(r2, df):
    """Bonferroni and Benjamini-Hochberg at 5%, any discovery"""
    s = r2.sort(descending=True).values[KI]
    h = s >= ten(beta.isf(0.05 * KG / NF, 0.5, df / 2))
    return (bool(h[0]), bool(h.any()))


def linear_only(U, R, n, z, idx):
    """T1 for one contrast; z: value of each droplet slot, unit norm"""
    return torch.cat([(w.reshape(len(w), R * n) @ U).abs().amax(1) ** 2 / R for w in z[idx].split(100)]).cpu().numpy()


def cell(name, N, seed, fn):
    f = O / f'{name}.csv'
    if f.exists():
        return
    N = 4 if PILOT else N
    t0 = time.time()
    gen = torch.Generator(D).manual_seed(20261228000 + zlib.crc32((TAG + name).encode()) % 10 ** 9)
    q = pd.DataFrame([dict(data=d, **fn(gen, d)) for d in range(N)])
    q.to_csv(f, index=False)
    p = [c for c in q if c.startswith('p_')]
    b = [c for c in q if c.startswith('d_')]
    print(f'{name} n={N} {time.time() - t0:.0f}s | ' + ' '.join((f'{c[2:]} {(q[c].dropna() <= 0.05).mean():.2f}' for c in p)) + ' ' + ' '.join((f'{c[2:]} {q[c].mean():.2f}' for c in b)), flush=True)


def full(Y, R, n, lev, Z, names, gen, heavy):
    """T1 for every contrast, TWO, the two standard corrections; ANY and the level-mean R2 only if heavy"""
    U = fast.prep(S.feats(Y))
    idx = relabel(R, n, gen)
    K = n // Z.shape[1]
    a = np.stack([linear_only(U, R, n, z[lev] / K ** 0.5, idx) for z in Z], 1)
    r = {'p_' + k: T.pval(a[:, j]) for j, k in enumerate(names)}
    b, h = corrected(((Z[0][lev] / K ** 0.5).repeat(R) @ U) ** 2 / R, R * (n - 1) - 1)
    r.update(d_bonferroni=b, d_BH=h, r2=a[0, 0], crit=np.quantile(a[1:, 0], 0.95))
    if len(Z) > 1:
        r['p_two'] = T.pval(a.max(1))
    if heavy:
        v, ob = spectra_stats(U, R, n, lev, Z, idx)
        assert abs(v[:, :len(Z)] - a).max() < 2e-05
        r.update(p_any=T.pval(v[:, len(Z)]), p_levelmean=T.pval(v[:, len(Z) + 1], 1e-06), levelmean=v[0, len(Z) + 1])
    return r


if PART == 'A':
    Z = ten([unit(C6), unit(np.log10(1 + C6))])
    lev = torch.arange(6, device=D)

    def go(nm, sh, h, R, g):
        return lambda gen, d: full(noise(nm, R, 6, gen) + g * S.EF[sh] * ten(h, torch.float64)[None, :, None], R, 6, lev, Z, ('linear', 'log'), gen, d < 100)
    for nm in ('N3', 'N4'):
        for R in (3, 5):
            cell(f'A_{nm}_null_R{R}', 500, 0, go(nm, 'logQ', C6 * 0, R, 0))
        for sh, R, g in (('logQ', 3, 2), ('logQ', 5, 1), ('n', 3, 2), ('n', 5, 2)):
            for k, h in RESP.items():
                cell(f'A_{nm}_{sh}_{k}_R{R}_g{g}', 300, 0, go(nm, sh, h, R, g))
if PART == 'B':

    def go(R, L, K, g):
        lev = torch.arange(L, device=D).repeat(K)
        h = np.linspace(0, 1, L)
        Z = ten([unit(h)])
        e = g * S.EF['logQ'] * ten(h, torch.float64)[lev][None, :, None]
        return lambda gen, d: full(noise('N3', R, L * K, gen) + e, R, L * K, lev, Z, ('linear',), gen, False)
    for L in (4, 5, 6, 8, 10):
        for R in (3, 5, 8):
            for g, N in ((0, 400), (1, 200), (2, 200)):
                cell(f'B_L{L}_K1_R{R}_g{g}', N, 0, go(R, L, 1, g))
    for L, K, R in ((3, 5, 2), (3, 2, 5), (3, 1, 10), (2, 3, 5), (6, 1, 5)):
        for g in (0, 1):
            cell(f'B30_L{L}_K{K}_R{R}_g{g}', 300, 0, go(R, L, K, g))
if PART == 'C':
    z = ten(unit(C6))
    h = ten(C6 / 100, torch.float64)

    def go(R, m, s):

        def f(gen, d):
            b = m + s * torch.randn(R, device=D, dtype=torch.float64, generator=gen)
            return dict(p_T1=T.pval(linear_only(fast.prep(S.feats(noise('N3', R, 6, gen) + b[:, None, None] * h[None, :, None] * S.EF['logQ'])), R, 6, z, relabel(R, 6, gen))))
        return f
    for R in (3, 5, 8):
        for m, s, N in ((2, 0, 300), (2, 1, 300), (2, 2, 300), (0, 2, 400)):
            cell(f'C_R{R}_mean{m}_sd{s}', N, 0, go(R, m, s))
if PART == 'D':
    z = ten(unit(C6))
    h = ten(C6 / 100, torch.float64)
    pos = torch.arange(6, device=D)

    def order(kind, R, gen):
        """position (0-5) of each level in each run"""
        if kind == 'ascending':
            return pos.expand(R, 6)
        if kind == 'alternating':
            return torch.stack([pos if r % 2 == 0 else pos.flip(0) for r in range(R)])
        if kind == 'blankfirst':
            return torch.cat([torch.zeros(R, 1, device=D, dtype=torch.long), 1 + torch.rand(R, 5, device=D, generator=gen).argsort(1)], 1)
        return torch.rand(R, 6, device=D, generator=gen).argsort(1)

    def go(kind, R, dr, g):

        def f(gen, d):
            Y = noise('N3', R, 6, gen)
            q = (order(kind, R, gen).double() - 2.5) / 5
            Y = Y + dr * S.EF['logQ'] * q[:, :, None] + g * S.EF['logQ'] * h[None, :, None]
            return dict(p_T1=T.pval(linear_only(fast.prep(S.feats(Y)), R, 6, z, relabel(R, 6, gen))))
        return f
    for R in (4, 5):
        for kind in ('ascending', 'blankfirst', 'alternating', 'random'):
            for dr in (1, 2):
                cell(f'D_{kind}_R{R}_drift{dr}_g0', 400, 0, go(kind, R, dr, 0))
            cell(f'D_{kind}_R{R}_drift2_g2', 200, 0, go(kind, R, 2, 2))
            cell(f'D_{kind}_R{R}_drift0_g2', 200, 0, go(kind, R, 0, 2))
if PART == 'E':
    z = ten(unit(C6))
    h = ten(C6 / 100, torch.float64)

    def go(nm, sh, R):

        def f(gen, d):
            Y = noise(nm, R, 6, gen)
            idx = relabel(R, 6, gen)
            lo, hi = (-3.0, 4.0)
            for _ in range(7):
                m = (lo + hi) / 2
                p = T.pval(linear_only(fast.prep(S.feats(Y + 2 ** m * S.EF[sh] * h[None, :, None])), R, 6, z, idx))
                if p <= 0.05:
                    hi = m
                else:
                    lo = m
            return dict(g80=2 ** ((lo + hi) / 2))
        return f
    for nm in ('N3', 'N4'):
        for sh in ('logQ', 'n', 'R0', 'C1', 'bump3k', 'bump1M'):
            for R in (3, 4, 5):
                cell(f'E_{nm}_{sh}_R{R}', 100, 0, go(nm, sh, R))
                q = pd.read_csv(O / f'E_{nm}_{sh}_R{R}.csv').g80
                g = np.quantile(q, 0.8)
                print(f'   {nm} {sh} R={R}: g80 {g:.2f} = {100 * (10 ** (0.00886 * g) - 1):.1f}% of |Z|', flush=True)
if PART == 'F':
    Z = [ten(unit(C6)), ten(unit(np.log10(1 + C6)))]
    pos = torch.arange(6, device=D)
    rows = []

    def position(kind, R, gen):
        if kind == 'ascending':
            return pos.expand(R, 6)
        if kind == 'blankfirst':
            return torch.cat([torch.zeros(R, 1, device=D, dtype=torch.long), 1 + torch.rand(R, 5, device=D, generator=gen).argsort(1)], 1)
        return torch.rand(R, 6, device=D, generator=gen).argsort(1)
    for R in (4, 5):
        for kind in ('ascending', 'blankfirst', 'random'):
            for dr in (1, 2):
                gen = torch.Generator(D).manual_seed(20261230 + R * 100 + dr * 10 + len(kind))
                p = []
                for _ in range(4 if PILOT else 400):
                    Y = noise('N3', R, 6, gen)
                    q = (position(kind, R, gen).double() - 2.5) / 5
                    U = fast.prep(S.feats(Y + dr * S.EF['logQ'] * q[:, :, None]))
                    i = relabel(R, 6, gen)
                    a = np.stack([linear_only(U, R, 6, z, i) for z in Z], 1)
                    p.append([T.pval(a[:, 0]), T.pval(a[:, 1]), T.pval(a.max(1))])
                r = (np.array(p) <= 0.05).mean(0)
                rows.append(dict(order=kind, runs=R, drift=dr, sets=len(p), linear=r[0], log=r[1], two=r[2]))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(O / 'F_order_two_scales.csv', index=False)
