"""Choice of the smooth noise: the share and the correlation length that agree best with the measured droplets.
For every run, the variance outside the leading directions of the other runs is compared between measured and simulated droplets.
Usage: python src/noise_calibration.py
"""
import model as P
import numpy as np
import pandas as pd
import torch
from config import OUT
from engine import D
t = lambda v: torch.as_tensor(np.asarray(v), device=D, dtype=torch.float64)
Dr = P.RES
key = P.key
runs = P.runs
sd = np.sqrt((Dr ** 2).sum(0) / 60)
lf = np.log10(P.f)
KS = (1, 2, 3, 5, 8, 12, 20, 30)


def curve(B):  # B: n x 12 x 6 x 500 standardised droplets
    B = B - B.mean(2, keepdim=True)
    out = []
    for r in range(12):
        tr = [i for i in range(12) if i != r]
        V = torch.linalg.eigh(B[:, tr].flatten(1, 2) @ B[:, tr].flatten(1, 2).transpose(1, 2))
        X = B[:, tr].flatten(1, 2)
        ev, U = V
        h = B[:, r]
        # right singular vectors for the leading components
        idx = torch.arange(65, 65 - 30, -1, device=D)
        u = U[:, :, idx]
        s = ev[:, idx].clamp_min(1e-30).sqrt()
        R = X.transpose(1, 2) @ u / s[:, None]
        pr = h @ R
        tot = (h ** 2).sum((1, 2))
        out.append(torch.stack([(tot - (pr[:, :, :k] ** 2).sum((1, 2))) / 5 / 500 for k in KS], 1))
    return torch.stack(out, 1).mean(1)


real = np.array([Dr[key == r] / sd for r in runs])
cr = curve(t(real)[None])[0].cpu().numpy()
g = torch.Generator(D).manual_seed(20261225)
Dw = t(P.Dw / sd)
rows = []
lag = np.abs(lf[:, None] - lf[None])
Z = np.zeros((250, 250))


def kern(ls):
    k = np.exp(-0.5 * (lag / ls) ** 2)
    return np.block([[k, Z], [Z, k]])


for ls in (0.05, 0.1, 0.2, 0.4):
    L = np.linalg.cholesky(kern(ls) + 1e-09 * np.eye(500))
    Lt = t(L.T)
    for a in (0, 0.002, 0.005, 0.01, 0.02):
        if a == 0 and ls > 0.05:
            continue
        e = torch.randn(24, 12, 6, 72, device=D, dtype=torch.float64, generator=g) @ Dw * np.sqrt(1 - a) + torch.randn(24, 12, 6, 500, device=D, dtype=torch.float64, generator=g) @ Lt * np.sqrt(a) + 0.0135 * torch.randn(24, 12, 6, 500, device=D, dtype=torch.float64, generator=g)
        c = curve(e).mean(0).cpu().numpy()
        rows.append(dict(length=ls, alpha=a, **{f'K{k}': v for k, v in zip(KS, c)}, misfit=np.sqrt(np.mean(np.log(c[3:] / cr[3:]) ** 2))))
r = pd.DataFrame(rows).sort_values('misfit')
r.to_csv(OUT / 'noise_calibration.csv', index=False)
print('real', dict(zip(KS, cr.round(5))))
print(r.round(5).head(8).to_string(index=False))
print(r[r.alpha == 0].round(5).to_string(index=False))
