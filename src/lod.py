"""Limit of detection (LOD) after a feature search. X: runs x levels x features (double).
LOD_b: SD between runs of the droplet at the blank level. LOD_i: SD between runs of the intercepts. LOD_w: residual SD within runs.
Rules of the search: 'U' lowest LOD_b and 'UI' lowest LOD_i among features with a level-mean R2 >= 0.95; 'W' lowest LOD_w,
which is the feature with the largest within-run R2.
"""
import torch
INF = float('inf')


class Fold:
    """per-run sums, so that every subset of runs is evaluated without touching the spectra again"""

    def __init__(s, X, c):
        X = X - X.mean((0, 1))
        s.X = X
        s.R, s.L, _ = X.shape
        s.c = c
        s.cb = c.mean()
        s.S = ((c - s.cb) ** 2).sum()
        s.m = X.mean(1)
        D = X - s.m[:, None]
        s.b = torch.einsum('rlf,l->rf', D, c - s.cb) / s.S
        s.ss = (D ** 2).sum(1)
        s.i = s.m - s.b * s.cb
        s.x0 = X[:, 0]

    def stats(s, T, k=None):
        """LOD_b, LOD_i, LOD_w, level-mean R2, slope, mean for the runs in T; k: features or None for all"""
        g = (lambda a: a[T]) if k is None else lambda a: a[T][:, k]
        n = len(T)
        b = g(s.b)
        sl = b.mean(0)
        A = sl.abs()
        rs = (g(s.ss).sum(0) - n * s.S * sl ** 2).clamp_min(0)
        W = 3.3 * (rs / (n * (s.L - 1) - 1)).sqrt() / A
        if n > 1:
            B = 3.3 * g(s.x0).std(0) / A
            I = 3.3 * g(s.i).std(0) / A
        else:
            B = I = torch.full_like(W, INF)
        M = sum((s.X[t] if k is None else s.X[t][:, k] for t in T)) / n
        M = M - M.mean(0)
        r2 = s.S * sl ** 2 / (M ** 2).sum(0)
        z = lambda v: torch.nan_to_num(v, nan=INF, posinf=INF)
        return (z(B), z(I), z(W), torch.nan_to_num(r2, nan=0.0, posinf=0.0), sl, g(s.m).mean(0))

    def select(s, T, rules):
        B, I, W, r2, _, _ = s.stats(T)
        o = {}
        for q in rules:
            if q == 'W':
                o[q] = (int(W.argmin()), True)
                continue
            v = torch.where(r2 >= 0.95, B if q == 'U' else I, INF)
            k = int(v.argmin())
            ok = bool(torch.isfinite(v[k]))
            o[q] = (k if ok else int(r2.argmax()), ok)
        return o

    def convert(s, h, T, k):
        """held-out run h in concentration units: blank value, intercept, slope, residual sum of squares, sum of squares and number of the levels"""
        b = s.b[T][:, k].mean()
        y = (s.X[h][:, k] - s.m[T][:, k].mean()) / b + s.cb
        bh = ((y - y.mean()) * (s.c - s.cb)).sum() / s.S
        a = y.mean() - bh * s.cb
        r = y - a - bh * s.c
        return (float(y[0]), float(a), float(bh), float((r ** 2).sum()), float(s.S), s.L)


def pooled(v):
    """LOD_w around one common slope: residuals around the lines of the runs plus the differences between their slopes"""
    R = len(v)
    S, L = v[0][4:6]
    b = sum((x[2] for x in v)) / R
    if b <= 0:
        return INF
    return 3.3 * ((sum((x[3] for x in v)) + S * sum(((x[2] - b) ** 2 for x in v))) / (R * (L - 1) - 1)) ** 0.5 / b


def combine(v, cb):
    """v: list of convert() results, one per run. Returns LOD_b, LOD_i, LOD_w and the mean slope"""
    w = pooled(v)
    v = torch.tensor(v, dtype=torch.float64)
    R = len(v)
    b = float(v[:, 2].mean())
    if b <= 0:
        return (INF, INF, INF, b)
    f = lambda a: 3.3 * float(((R - 1) / R * ((a - cb * (1 - b)) ** 2).mean()).sqrt()) / b
    return (f(v[:, 0]), f(v[:, 1]), w, b)


def estimates(X, c, rules=('U', 'UI', 'W')):
    """apparent, fixed-feature and run-held-out LODs for every rule"""
    F = Fold(X, c)
    R = F.R
    A = list(range(R))
    full = F.select(A, rules)
    fold = []
    for h in A:
        T = [r for r in A if r != h]
        fold.append((T, F.select(T, rules)))
    o = {}
    for q, (k, ok) in full.items():
        ap = [float(v[0]) for v in F.stats(A, [k])[:3]]
        fx = combine([F.convert(h, T, k) for h, (T, _) in enumerate(fold)], float(F.cb))
        ho = combine([F.convert(h, T, s[q][0]) for h, (T, s) in enumerate(fold)], float(F.cb))
        o[q] = dict(k=k, ok=ok, app=ap, fix=fx, held=ho, same=sum((s[q][0] == k for _, s in fold)))
    return o


def chance(X, c, idx, rules=('U', 'UI', 'W'), chunk=20):
    """lowest LOD of each rule for every labelling; idx: labellings x R x L (droplet used at each level), first row identity"""
    X = X - X.mean((0, 1))
    sc = X.std((0, 1))
    X = torch.nan_to_num(X / sc, nan=0, posinf=0, neginf=0)
    R, L, _ = X.shape
    cb = c.mean()
    S = ((c - cb) ** 2).sum()
    m = X.mean(1)
    D = X - m[:, None]
    ss = (D ** 2).sum((0, 1))
    cc = c - cb
    o = []
    for w in idx:
        i = w.argsort(1)
        b = torch.stack([cc[i[r]] @ D[r] for r in range(R)]) / S
        sl = b.mean(0)
        A = sl.abs()
        r = []
        M = 0
        for q in range(R):
            M = M + X[q][w[q]]
        M = M / R
        M = M - M.mean(0)
        ok = S * sl ** 2 >= 0.95 * (M ** 2).sum(0)
        for q in rules:
            if q == 'W':
                v = ((ss - R * S * sl ** 2).clamp_min(0) / (R * (L - 1) - 1)).sqrt() / A
            else:
                v = torch.where(ok, (torch.stack([X[r_][w[r_, 0]] for r_ in range(R)]) if q == 'U' else m - b * cb).std(0) / A, INF)
            r.append(3.3 * float(torch.nan_to_num(v, nan=INF).min()))
        o.append(r)
    return torch.tensor(o, dtype=torch.float64)
