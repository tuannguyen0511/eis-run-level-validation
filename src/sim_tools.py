"""Small helpers of the simulations: channels and single features of simulated spectra, and the covariance of the smooth noise."""
import numpy as np
import torch

import engine
import noise_and_tests as S


def channels(Y):
    """Spectra (..., 500) -> droplets x 1500 channels in the order |Z|, Re, Im, G, B, phase."""
    s = Y.reshape(-1, 500)
    m, phase = 10 ** s[:, :250], s[:, 250:]
    c, i = torch.cos(torch.deg2rad(phase)), torch.sin(torch.deg2rad(phase))
    return torch.cat((m, m * c, m * i, c / m, -i / m, phase), 1)


def one(ch, k):
    """Candidate feature number k from the channels."""
    if k < 1500:
        return ch[:, k]
    k -= 1500
    n = len(engine.A_)
    if k < n:
        return ch[:, engine.A_[k]] / ch[:, engine.B_[k]]
    return ch[:, engine.C_[k - n]] - ch[:, engine.E_[k - n]]


def smooth_covariance(share):
    return (1 - share) * S.Sw + share * S.dg @ S.SM @ S.dg + 1.35e-2 ** 2 * np.diag(S.sd ** 2)


def factor(M):
    e, v = np.linalg.eigh(M)
    return S.t(v * np.sqrt(np.clip(e, 0, None)))
