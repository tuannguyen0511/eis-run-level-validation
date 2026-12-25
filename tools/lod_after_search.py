"""Limit of detection (LOD) of a feature that was selected from many candidates.

  python lod_after_search.py data.csv [--levels 6] [--permutations 199] [--seed 1] [--shared]

Reports three numbers for two selection rules:
  apparent LOD   the usual formula on the same data that were used for the selection
  chance LOD     5% quantile of the lowest LOD that the same search reaches on permuted labels;
                 an apparent LOD above this value is no evidence for a relation
  run-held-out LOD   the search is repeated without each run, and the LOD is computed from the held-out runs;
                 "inf" means that no limit can be given
Rules: "blank" = lowest 3.3 SD(blank)/slope among features with level-mean R2 >= 0.95;
"within" = largest within-run R2, LOD = 3.3 (residual SD within runs)/slope.
The lowest concentration is taken as the blank. Requires NumPy and SciPy.
"""
import argparse
import numpy as np
from within_run import feature_blocks, read_table


def all_features(spectra, names):
    X, label = [], []
    for block, name in feature_blocks(spectra, names):
        X.append(block)
        label += [name(k) for k in range(block.shape[2])]
    return np.concatenate(X, 2), label


def search(X, c, rule):
    """Index and LOD of the best feature. X: runs x levels x features."""
    R, L, _ = X.shape
    d = c - c.mean()
    S = d @ d
    X = X - X.mean((0, 1))
    D = X - X.mean(1, keepdims=True)
    slope = np.tensordot(D, d, (1, 0)).mean(0) / S
    with np.errstate(divide="ignore", invalid="ignore"):
        if rule == "within":
            rest = np.maximum((D ** 2).sum((0, 1)) - R * S * slope ** 2, 0)
            lod = 3.3 * np.sqrt(rest / (R * (L - 1) - 1)) / abs(slope)
        else:
            M = X.mean(0)
            r2 = np.nan_to_num(S * slope ** 2 / ((M - M.mean(0)) ** 2).sum(0))
            lod = np.where(r2 >= 0.95, 3.3 * X[:, 0].std(0, ddof=1) / abs(slope), np.inf)
    lod = np.nan_to_num(lod, nan=np.inf, posinf=np.inf)
    k = int(lod.argmin())
    if np.isfinite(lod[k]):
        return k, float(lod[k])
    return (int(r2.argmax()) if rule == "blank" else k), np.inf


def held_out_lod(X, c, rule):
    """LOD from runs that took no part in the selection."""
    R, L, _ = X.shape
    if R < (3 if rule == "blank" else 2):
        raise ValueError("too few runs")
    d = c - c.mean()
    S = d @ d
    blank, slope, values = [], [], []
    for h in range(R):
        train = np.delete(X, h, 0)
        k, _ = search(train, c, rule)
        t = train[:, :, k]
        s = ((t - t.mean(1, keepdims=True)) @ d).mean() / S
        y = (X[h, :, k] - t.mean()) / s + c.mean()
        b = (y - y.mean()) @ d / S
        blank.append(y[0])
        slope.append(b)
        values.append(y - y.mean())
    b = np.mean(slope)
    if b <= 0:
        return np.inf
    if rule == "within":
        # residuals around one common slope, as in search(); differences of slope between runs count as error
        rest = ((np.array(values) - b * d) ** 2).sum()
        return float(3.3 * np.sqrt(rest / (R * (L - 1) - 1)) / b)
    e = np.array(blank) - (c[0] * b + c.mean() * (1 - b))
    return float(3.3 * np.sqrt((R - 1) / R * np.mean(e ** 2)) / b)


def chance_lod(X, c, rule, permutations=199, seed=1, shared=False, alpha=0.05):
    """5% quantile of the lowest LOD on labels permuted inside runs."""
    R, L, _ = X.shape
    g = np.random.default_rng(seed)
    v = []
    for _ in range(permutations):
        o = [g.permutation(L)] * R if shared else [g.permutation(L) for _ in range(R)]
        v.append(search(np.stack([X[r][o[r]] for r in range(R)]), c, rule)[1])
    return float(np.sort(v)[max(int(alpha * (permutations + 1)) - 1, 0)])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("data")
    a.add_argument("--levels", type=int)
    a.add_argument("--permutations", type=int, default=199)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--shared", action="store_true", help="same permutation in all runs (runs share their solutions)")
    a = a.parse_args()
    Y, conc, names = read_table(a.data, a.levels)
    X, label = all_features(Y, names)
    c = np.array(conc, float)
    print(f"{X.shape[2]} features, {X.shape[0]} runs, highest level {c[-1]:g}")
    for rule in ("blank", "within"):
        k, lod = search(X, c, rule)
        print(f"{rule:7s} apparent {lod:.3g}   chance {chance_lod(X, c, rule, a.permutations, a.seed, a.shared):.3g}"
              f"   run-held-out {held_out_lod(X, c, rule):.3g}   feature {label[k]}")
