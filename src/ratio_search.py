"""LOD-ranked search for each hormone: level-mean R2 in sample, prediction of held-out runs, and permuted labels.

Usage: python src/ratio_search.py [PERMUTATIONS]
"""
import sys

import numpy as np
import pandas as pd
import torch

from config import DATA, LEVELS, OUT
from engine import D, evaluate, permutations, standardise


def main(n):
    x = np.load(DATA / "feature_cache.npy", mmap_mode="r")
    order = pd.read_csv(DATA / "droplet_order.csv")
    rows = []
    for e, c in LEVELS.items():
        u = order[(order.exp == e) & ~order.extra.astype(bool)].sort_values(["run", "code"])
        R = u.run.nunique()
        X = standardise(torch.as_tensor(np.array(x[u.index]), device=D)).reshape(R, 6, -1)
        a = evaluate(X, c, permutations(R, n, torch.Generator(D).manual_seed(20261223)))
        p = (1 + (a["rho"][1:] >= a["rho"][0] - 1e-9).sum()) / (n + 1)
        rows.append(dict(hormone=e, feature=a["sel"][0], level_mean_R2=a["R2"][0], held_out_rho=a["rho"][0], p_rho=p,
                         held_out_Q2=a["Q2"][0], permuted_R2_above_095=(a["R2max"][1:] >= 0.95).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "ratio_search.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
