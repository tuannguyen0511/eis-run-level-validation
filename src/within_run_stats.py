"""Statistics of the feature search. X: runs x levels x features. z: concentration on any scale, unit norm (see unit).
t1: largest within-run R2. t2: largest squared t of the slopes of the runs. t3: largest R2 of the level means.
"""
import numpy as np
import torch
from engine import D


def unit(c):
    c = torch.as_tensor(np.asarray(c, float), device=D, dtype=torch.float32)
    c = c - c.mean()
    return c / c.norm()


def centre(X):
    """within-run centring; double precision avoids cancellation"""
    X = X.double()
    return X - X.mean(1, keepdim=True)


def inverse(idx):
    return idx.argsort(2)  # level assigned to each droplet when droplets are re-indexed by idx


def t1(Xc, z, idx, chunk=100):
    """max over features of the within-run R2 for every labelling"""
    R, L, F = Xc.shape
    S = (Xc ** 2).sum((0, 1)).sqrt()
    U = torch.nan_to_num(Xc / S, nan=0, posinf=0, neginf=0).float().reshape(R * L, F) / np.sqrt(R)
    Zp = z[inverse(idx)].reshape(len(idx), R * L)
    o = []
    k = []
    for w in Zp.split(chunk):
        m, s = (w @ U).abs().max(1)
        o.append(m ** 2)
        k.append(s)
    return (torch.cat(o).cpu().numpy(), torch.cat(k).cpu().numpy())


def t2(Xc, z, idx, chunk=50):
    """max over features of the squared one-sample t of the per-run slopes"""
    R, L, F = Xc.shape
    U = torch.nan_to_num(Xc / (Xc ** 2).sum((0, 1)).sqrt(), nan=0, posinf=0, neginf=0).float()
    Zp = z[inverse(idx)]
    o = []
    for w in Zp.split(chunk):
        s = 0
        q = 0
        for r in range(R):
            b = w[:, r] @ U[r]
            s = s + b
            q = q + b * b
        m = s / R
        v = (q - R * m * m).clamp_min(1e-12) / (R - 1)
        o.append((m * m * R / v).max(1).values)
    return torch.cat(o).cpu().numpy()


def t3(Xc, z, idx, chunk=50):
    """max over features of the R2 of the level means"""
    R, L, F = Xc.shape
    U = torch.nan_to_num(Xc / (Xc ** 2).sum((0, 1)).sqrt(), nan=0, posinf=0, neginf=0).float()
    o = []
    for w in idx.split(chunk):
        M = 0
        for r in range(R):
            M = M + U[r][w[:, r]]
        M = M / R
        n = torch.einsum('plf,l->pf', M, z) ** 2
        o.append(torch.nan_to_num(n / (M * M).sum(1), nan=0).amax(1))
    return torch.cat(o).cpu().numpy()


def pval(a, eps=1e-07):
    return (1 + (a[1:] >= a[0] - eps).sum()) / len(a)
