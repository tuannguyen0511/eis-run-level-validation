"""Faster versions of t1, t2 and t3 of within_run_stats.py that share one normalised feature matrix (names T1, T2, T3).
"""
import torch
import numpy as np
import within_run_stats as T


def prep(X):
    """X: R x L x F double -> within-run centred, scaled to unit total within-run sum of squares, float32, RL x F"""
    Xc = X - X.mean(1, keepdim=True)
    s = (Xc * Xc).sum((0, 1)).sqrt()
    return torch.nan_to_num(Xc / s, nan=0, posinf=0, neginf=0).float().flatten(0, 1)


def all_t(U, z, idx, R, L, chunk=50, want=('T1', 'T2', 'T3')):
    o = {k: [] for k in want}
    inv = T.inverse(idx)
    Zp = z[inv]  # P x R x L
    for a in range(0, len(idx), chunk):
        w = Zp[a:a + chunk]
        p = len(w)
        if 'T2' in want:
            s = 0
            q = 0
            for r in range(R):
                b = w[:, r] @ U[r * L:r * L + L]
                s = s + b
                q = q + b * b
            if 'T1' in want:
                o['T1'].append(s.abs().amax(1) ** 2 / R)
            m = s / R
            o['T2'].append((m * m * R / ((q - R * m * m).clamp_min(1e-12) / (R - 1))).amax(1))
            del q, b, m
        elif 'T1' in want:
            s = w.reshape(p, R * L) @ U
            o['T1'].append(s.abs().amax(1) ** 2 / R)
        if 'T3' in want:
            H = torch.nn.functional.one_hot(inv[a:a + chunk], L).float().permute(0, 3, 1, 2).reshape(p * L, R * L)  # level l of labelling p collects one droplet per run
            M = (H @ U).reshape(p, L, -1)
            n = torch.einsum('plf,l->pf', M, z) ** 2
            o['T3'].append(torch.nan_to_num(n / (M * M).sum(1), nan=0).amax(1))
            del M, n, H
    return {k: torch.cat(v).cpu().numpy() for k, v in o.items()}
