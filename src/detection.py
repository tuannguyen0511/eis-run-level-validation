"""Detection, quantification and mixtures from the six circuit features, always scored on held-out runs.

Usage: python src/detection.py [PERMUTATIONS] [WORKERS]
detection       blank against the other levels, L2-regularised logistic regression, AUROC
quantification  log10(concentration + 1), partial least squares with two components, Spearman rho
mixtures        high against low level of one hormone, logistic regression, balanced accuracy
p from labels permuted inside runs, with the Holm adjustment over the nine tests. For the detection, all positions
of the blank are also enumerated (6 to the power of the number of runs) if there are at most 1296.
"""
import itertools
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from config import DATA, OUT

SEED = 20261126
FEATURES = ["t0_logR0", "t0_logQ", "t0_n", "slope_logR0", "slope_logQ", "slope_n"]


def predict(X, y, run, task):
    """Predictions of every run from the other runs."""
    out = np.empty(len(y))
    for r in np.unique(run):
        tr, te = run != r, run == r
        m, s = X[tr].mean(0), X[tr].std(0)
        a, b = (X[tr] - m) / s, (X[te] - m) / s
        if task == "quantification":
            out[te] = PLSRegression(n_components=2, scale=False).fit(a, y[tr]).predict(b).ravel()
        else:
            out[te] = LogisticRegression(C=1.0).fit(a, y[tr]).predict_proba(b)[:, 1]
    return out


def score(y, p, task):
    if task == "detection":
        return roc_auc_score(y, p)
    if task == "quantification":
        return spearmanr(y, p).statistic
    return balanced_accuracy_score(y, p >= 0.5)


def evaluate(y, X, run, task):
    warnings.filterwarnings("ignore")
    return score(y, predict(X, y, run, task), task)


def main(n, workers):
    d = pd.read_csv(DATA / "droplets.csv").merge(pd.read_csv(DATA / "circuit_features.csv"), on="droplet_id")
    d = d.sort_values("droplet_id").reset_index(drop=True)
    keys = np.random.default_rng(SEED).random((n, len(d)))
    rows, scores = [], []
    with ProcessPoolExecutor(workers) as pool:
        for task in ("detection", "quantification", "mixtures"):
            for h, exp in enumerate(("COR", "NPE", "EPI")):
                i = np.flatnonzero((d.exp == ("MIX" if task == "mixtures" else exp)) & ~d.extra)
                g = d.iloc[i]
                X, run = g[FEATURES].to_numpy(), g.run.to_numpy()
                y = {"detection": lambda: (g.code != "C0").astype(int), "quantification": lambda: np.log10(g.conc + 1),
                     "mixtures": lambda: g.code.str[h].eq("H").astype(int)}[task]().to_numpy()
                work = partial(evaluate, X=X, run=run, task=task)
                perm = np.tile(np.arange(len(y)), (n, 1))
                for r in np.unique(run):
                    j = np.flatnonzero(run == r)
                    perm[:, j] = j[np.argsort(keys[:, i[j]], axis=1, kind="stable")]
                obs = work(y)
                null = np.array(list(pool.map(work, y[perm], chunksize=16)))
                row = dict(task=task, hormone=exp, score=obs, p=(1 + (null >= obs).sum()) / (n + 1))
                if task == "detection":
                    s = predict(X, y, run, task)
                    row["blanks_correct"] = f"{int((s[y == 0] < 0.5).sum())}/{int((y == 0).sum())}"
                    scores.append(g[["exp", "run", "code", "position"]].assign(score=s))
                    R = np.unique(run)
                    if 6 ** len(R) <= 1296:
                        pos = g.position.to_numpy()
                        Y = np.array([(pos != np.array(c)[np.searchsorted(R, run)]).astype(int) for c in itertools.product(range(1, 7), repeat=len(R))])
                        a = np.round(list(pool.map(work, Y, chunksize=16)), 10)
                        row["p_all_positions"] = np.mean(a >= round(obs, 10))
                rows.append(row)
                print(row, flush=True)
    t = pd.DataFrame(rows)
    o = np.argsort(t.p.to_numpy(), kind="stable")
    t.loc[o, "p_holm"] = np.minimum(np.maximum.accumulate(t.p.to_numpy()[o] * np.arange(len(t), 0, -1)), 1)
    t.to_csv(OUT / "detection.csv", index=False)
    pd.concat(scores).to_csv(OUT / "detection_scores.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, int(sys.argv[2]) if len(sys.argv) > 2 else None)
