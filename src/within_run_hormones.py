"""Within-run test of the hormone data (primary analysis) and seven secondary analyses.
Usage: python src/within_run_hormones.py [PERMUTATIONS]     (99999 in the paper)
T1 within-run R2; KK the same from 100 Hz to 35 MHz; position-adjusted T1; nested prediction of held-out runs; RHT and EXT regularised
Hotelling tests with the covariance of the same and of the other hormones; trends compared between hormones; transfer to the mixtures.
"""
import sys
import itertools
import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
import engine
import noise_and_tests as S
import within_run_stats as T
from config import DATA, LEVELS as LV, MIXTURES as ordm, OUT
SD = 20261228
A = S.A
D = S.D
t = S.t
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 99999
gen = torch.Generator(D).manual_seed(SD)
rng = np.random.default_rng(SD)
out = {}
f4 = A.f
o = pd.read_csv(DATA / 'droplet_order.csv')
cache = np.load(DATA / 'feature_cache.npy', mmap_mode='r')
q = pd.read_csv(DATA / 'qc_final.csv')
q = q[q.qc_keep & ~q.extra]


def spec(ids):
    return np.array([A.L[q[q.droplet_id == d].spectrum_index].mean(0) for d in ids])


def load(e):
    u = o[(o.exp == e) & ~o.extra.astype(bool)].sort_values(['run', 'code'])
    R = u.run.nunique()
    assert len(u) == 6 * R
    ix = u.index.to_numpy().reshape(R, 6).copy()
    sp = spec(u.droplet_id).reshape(R, 6, 500)
    cd = u.code.to_numpy().reshape(R, 6)
    return (t(np.array(cache[ix.ravel()])).reshape(R, 6, -1), t(sp), cd, list(u.run.unique()))


i1 = np.r_[np.arange(1500), engine.A_.cpu().numpy(), engine.C_.cpu().numpy()]
i2 = np.r_[np.arange(1500), engine.B_.cpu().numpy(), engine.E_.cpu().numpy()]
ok = (f4 >= 100) & (f4 <= 35000000.0)
KK = torch.as_tensor(ok[i1 % 250] & ok[i2 % 250], device=D)
QN = ['|Z|', 'Re', 'Im', 'G', 'B', 'phase']


def name(k):
    k = int(k)
    s = lambda i: f'{QN[i // 250]}({f4[i % 250]:.4g} Hz)'
    return s(k) if k < 1500 else s(i1[k]) + (' / ' if k < 1125750 else ' - ') + s(i2[k])


def pr(a):
    return float((1 + (a[1:] >= a[0] * (1 - 1e-07)).sum()) / len(a))


def rankp(M):  # calibrated smallest p over the columns, sort based
    n = len(M)
    P = np.empty_like(M)
    for j in range(M.shape[1]):
        s = np.sort(M[:, j])
        P[:, j] = (n - np.searchsorted(s, M[:, j] * (1 - 1e-12), 'left')) / n
    m = P.min(1)
    return (float((m <= m[0] + 1e-15).sum() / n), P[0].tolist())


Qp = S.torch.linalg.qr(torch.stack([torch.ones(6, device=D, dtype=torch.float64), torch.arange(6, device=D, dtype=torch.float64) - 2.5], 1), mode='complete')[0][:, 2:]
DT = {e: load(e) for e in LV}
ALL = {e: DT[e][1] - DT[e][1].mean(1, keepdim=True) for e in LV}
FRZ = {}
for e in LV:
    X, Y, _, rn = DT[e]
    R = len(X)
    z = T.unit(LV[e])
    t0 = time.time()
    Xc = X - X.mean(1, keepdim=True)
    ss = (Xc * Xc).sum((0, 1)).sqrt()
    U = torch.nan_to_num(Xc / ss, nan=0, posinf=0, neginf=0).float().flatten(0, 1)
    idx = engine.permutations(R, NP, gen)
    Zp = z[T.inverse(idx)].reshape(NP + 1, R * 6) / np.sqrt(R)
    a = []
    b = []
    for i, w in enumerate(Zp.split(100)):
        m = (w @ U).abs()
        if i == 0:
            v, k = m[0].max(0)
            kb = int((m[0] * KK).argmax())
        a.append(m.amax(1))
        b.append((m * KK).amax(1))
    a = (torch.cat(a) ** 2).cpu().numpy()
    b = (torch.cat(b) ** 2).cpu().numpy()
    k = int(k)
    r = dict(runs=R, T1_r2B=float(a[0]), T1_p=pr(a), T1_crit95=float(np.quantile(a[1:], 0.95)), T1_feature=name(k), KK_r2B=float(b[0]), KK_p=pr(b), KK_feature=name(kb))
    # position-adjusted T1 (random rotations inside runs)
    G = torch.einsum('ls,rlf->rsf', Qp, X)
    G = torch.nan_to_num(G / (G * G).sum((0, 1)).sqrt(), nan=0, posinf=0, neginf=0).float().flatten(0, 1)
    zp = Qp.T @ z.double()
    n = float(zp.norm())
    vv = torch.randn(10000, R, 4, device=D, dtype=torch.float64, generator=gen)
    vv = vv / vv.norm(dim=2, keepdim=True) * n
    vv[0] = zp
    c = torch.cat([(w @ G).abs().amax(1) for w in vv.float().reshape(10000, R * 4).split(100)]).cpu().numpy()
    r['T1_position_adjusted_p'] = pr(c)
    del G
    # nested leave-one-run-out with T1 selection
    P2 = min(1000, NP + 1)
    C = torch.as_tensor(LV[e], device=D, dtype=torch.float64)
    H = {'raw': [], 'blank': []}
    for h in range(R):
        tr = [i for i in range(R) if i != h]
        ii = torch.tensor([i * 6 + j for i in tr for j in range(6)], device=D)
        Ut = Xc[tr].flatten(0, 1)
        st = (Ut * Ut).sum(0).sqrt()
        Un = torch.nan_to_num(Ut / st, nan=0, posinf=0, neginf=0).float()
        ks = []
        for w in Zp[:P2, ii].split(100):
            ks.append((w @ Un).abs().argmax(1))
        ks = torch.cat(ks)
        sl = (Zp[:P2, ii].double() * np.sqrt(R) * Ut[:, ks].T).sum(1) / len(tr) / float((C - C.mean()).norm())
        xh = torch.stack([X[h][idx[p, h], ks[p]] for p in range(P2)])
        mt = X[tr].mean((0, 1))[ks]
        H['raw'].append((xh - mt[:, None]) / sl[:, None] + C.mean())
        H['blank'].append((xh - xh[:, :1]) / sl[:, None])
    for kk, vv_ in H.items():
        ph = torch.stack(vv_, 1).cpu().numpy()
        y = np.tile(np.array(LV[e], float), (R, 1))
        rh = np.array([spearmanr(p.ravel(), y.ravel())[0] for p in ph])
        yy = y[:, 1:]
        Q2 = 1 - ((ph[0][:, 1:] - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
        r[f'nested_{kk}_rho'] = float(rh[0])
        r[f'nested_{kk}_p'] = float((1 + (rh[1:] >= rh[0] - 1e-12).sum()) / len(rh))
        r[f'nested_{kk}_Q2'] = float(Q2)
    # whole-spectrum statistics
    Yc = ALL[e].flatten(0, 1)
    nu = R * 5
    Us = z.double()[T.inverse(idx)].reshape(NP + 1, R * 6) / np.sqrt(R)
    s = ((Yc ** 2).sum(0) / nu).sqrt()
    Xs = Yc / s
    ev, Ve = torch.linalg.eigh(Xs @ Xs.T / nu)
    ev = ev.clamp_min(0)
    qf = lambda K: (Us @ K * Us).sum(1)
    rh = torch.stack([qf(Ve * (nu * ev / (ev + l)) @ Ve.T) for l in S.LAM], 1).cpu().numpy()
    r['RHT_A_p'], r['RHT_each'] = rankp(rh)
    ext = torch.cat([ALL[x].flatten(0, 1) for x in LV if x != e])
    ne = len(ext) // 6 * 5
    se = ((ext ** 2).sum(0) / ne).sqrt()
    E = ext / se
    Xe = Yc / se
    _, Se, Vt = torch.linalg.svd(E / np.sqrt(ne), full_matrices=False)
    Pj = Xe @ Vt.T
    rs = Xe @ Xe.T - Pj @ Pj.T
    ex = torch.stack([qf(Pj / (Se ** 2 + l) @ Pj.T + rs / l) for l in S.LAM], 1).cpu().numpy()
    r['EXT_A_p'], r['EXT_each'] = rankp(ex)
    sl = torch.einsum('rlf,l->f', ALL[e], z.double()) / R
    w = torch.linalg.solve(E.T @ E / ne + 0.01 * torch.eye(500, device=D, dtype=torch.float64), sl / se) / se
    FRZ[e] = (k, float(torch.sign((Zp[0] @ U)[k])), w)
    out[e] = r
    print(e, json.dumps(r, indent=0), round(time.time() - t0), 's', flush=True)
    del U, Xc
# c. hormone-specific trend (run labels permuted)
B = torch.cat([ALL[e] for e in LV])
pc = torch.arange(6, device=D, dtype=torch.float64) - 2.5
pc = pc / pc.norm()
al = B.flatten(0, 1)
s = ((al ** 2).sum(0) / 60).sqrt()
b = torch.einsum('rlf,l->rf', B, pc) / s
Ca = (al / s).T @ (al / s) / 60
lab = np.repeat([0, 1, 2], [len(DT[e][0]) for e in LV])
Ks = [(b @ torch.linalg.solve(Ca + l * torch.eye(500, device=D, dtype=torch.float64), b.T)).cpu().numpy() for l in S.LAM]
al12 = [lab]
n0, n1 = ((lab == 0).sum(), (lab == 1).sum())
for i in itertools.combinations(range(12), n0):
    rest = [x for x in range(12) if x not in i]
    for j in itertools.combinations(rest, n1):
        v = np.full(12, 2)
        v[list(i)] = 0
        v[list(j)] = 1
        al12.append(v)
al12 = np.array(al12)


def between(K, g):
    H = (al12 == g).astype(float)
    return (H @ K * H).sum(1) / H.sum(1)


tot = np.stack([sum((between(K, g) for g in range(3))) for K in Ks], 1)
out['trend_omnibus_p'], out['trend_each'] = rankp(tot)
for g, e in enumerate(LV):
    H = (al12 == g).astype(float)
    M = np.stack([((H / H.sum(1, keepdims=True) - (1 - H) / (1 - H).sum(1, keepdims=True)) @ K * (H / H.sum(1, keepdims=True) - (1 - H) / (1 - H).sum(1, keepdims=True))).sum(1) for K in Ks], 1)
    out[f'trend_{e}_vs_others_p'] = rankp(M)[0]
# d. frozen models on the mixture runs
u = o[(o.exp == 'MIX') & ~o.extra.astype(bool)].copy()
cod = sorted(u.code.unique())
assert sorted(ordm) == cod, cod
u['pos'] = u.code.map({c: i for i, c in enumerate(ordm)})
u = u.sort_values(['run', 'pos'])
XM = t(np.array(cache[u.index.to_numpy()])).reshape(4, 6, -1)
YM = t(spec(u.droplet_id)).reshape(4, 6, 500)
cm = list(itertools.combinations(range(6), 3))
for j, e in enumerate(LV):
    hl = np.array([1.0 if c[j] == 'H' else -1.0 for c in ordm])
    k, sg, w = FRZ[e]
    for nm, sc in (('T1_feature', (XM[:, :, k] * sg).cpu().numpy()), ('filter', (YM @ w).cpu().numpy())):
        obs = [v @ hl / 3 for v in sc]
        al_ = [np.array([2 * v[list(c)].sum() - v.sum() for c in cm]) / 3 for v in sc]
        d = al_[0]
        for v in al_[1:]:
            d = (d[:, None] + v[None]).ravel()
        p = float((d >= sum(obs) - 1e-12 * abs(sum(obs)) - 1e-300).mean())
        pq = Qp.cpu().numpy()
        hp = pq.T @ hl
        xp = sc @ pq
        ob = float((xp @ hp).sum())
        vv = rng.normal(size=(100000, 4, 4))
        vv /= np.linalg.norm(vv, axis=2, keepdims=True)
        nl = np.einsum('prs,rs->p', vv, xp) * np.linalg.norm(hp)
        au = np.mean([[(a > b) + 0.5 * (a == b) for a in v[hl > 0] for b in v[hl < 0]] for v in sc])
        out[f'mix_{e}_{nm}'] = dict(p=p, p_position_adjusted=float((1 + (nl >= ob).sum()) / 100001), within_run_auroc=float(au), runs_with_right_sign=int(sum((x > 0 for x in obs))))
print(json.dumps({k: v for k, v in out.items() if k not in LV}, indent=0))
(OUT / 'within_run_hormones.json').write_text(json.dumps(out, indent=1))
