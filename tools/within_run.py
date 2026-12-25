"""Within-run R2 test for calibrations selected from many spectral features.

Command line:
  python within_run.py data.csv [--levels 6] [--permutations 999] [--seed 1] [--shared]
  python within_run.py --threshold RUNS LEVELS [FEATURES] [SCALES]

data.csv: one row per specimen, columns "run", "concentration", then one column per channel.
Every run must contain every concentration exactly once. Requires NumPy and SciPy.
"""
import argparse
import csv
import numpy as np
from scipy.stats import beta


def planning_value(runs, levels, independent=10_000, alpha=0.05):
    """Critical within-run R2 for the best of `independent` unrelated features."""
    return float(beta.ppf((1 - alpha) ** (1 / independent), 0.5, (runs * (levels - 1) - 1) / 2))


def conservative_value(runs, levels, features=1_312_500, scales=2, alpha=0.05):
    """Bonferroni critical value for all features and concentration scales."""
    return float(beta.isf(alpha / (features * scales), 0.5, (runs * (levels - 1) - 1) / 2))


def feature_blocks(spectra, names):
    """Yield (features, name function): channels, then ratios and differences of each channel pair.

    A ratio is used only if its denominator is positive in all spectra. The concentration is not used.
    spectra: array (runs, levels, channels).
    """
    yield spectra, lambda k: names[k]
    for i in range(spectra.shape[2] - 1):
        rest = spectra[:, :, i + 1:]
        ok = np.flatnonzero((rest > 0).all((0, 1)))
        a = spectra[:, :, [i]]
        if len(ok):
            yield a / rest[:, :, ok], lambda k, i=i, ok=ok: f"{names[i]} / {names[i + 1 + ok[k]]}"
        yield a - rest, lambda k, i=i: f"{names[i]} - {names[i + 1 + k]}"


def within_run_test(spectra, concentration, names=None, permutations=999, seed=1, shared=False):
    """Largest within-run R2 over all features, judged against the same search on permuted labels.

    Labels are permuted independently inside each run. With shared=True the same permutation is used
    for all runs; this is needed when the runs share their solutions.
    """
    Y = np.asarray(spectra, float)
    R, L, F = Y.shape
    names = list(names) if names is not None else [str(k) for k in range(F)]
    z = np.asarray(concentration, float)
    z = z - z.mean()
    z /= np.linalg.norm(z)
    g = np.random.default_rng(seed)
    order = [np.tile(np.arange(L), (R, 1))]
    for _ in range(permutations):
        order.append(np.tile(g.permutation(L), (R, 1)) if shared else np.array([g.permutation(L) for _ in range(R)]))
    P = z[np.array(order)].reshape(permutations + 1, R * L).astype(np.float32)
    best = np.zeros(permutations + 1)
    top, top_name, count = -1.0, "", 0
    for X, label in feature_blocks(Y, names):
        D = X - X.mean(1, keepdims=True)
        ss = (D ** 2).sum((0, 1))
        scale = (X ** 2).sum((0, 1))
        D = D / np.sqrt(np.where(ss > 1e-20 * scale, ss, np.inf))
        r2 = (P @ D.reshape(R * L, -1).astype(np.float32)) ** 2 / R
        count += X.shape[2]
        k = int(r2[0].argmax())
        if r2[0, k] > top:
            top, top_name = float(r2[0, k]), label(k)
        best = np.maximum(best, r2.max(1))
    p = (1 + int((best[1:] >= best[0] - 1e-7).sum())) / (permutations + 1)
    return dict(within_run_R2=float(best[0]), feature=top_name, p=p, critical_value_5pct=float(np.quantile(best[1:], 0.95)),
                features=count, runs=R, levels=L, planning_value=planning_value(R, L, min(count, 10_000)),
                conservative_value=conservative_value(R, L, count, 1))


def read_table(path, lowest=None):
    """Read data.csv into (runs, levels, channels), concentrations and channel names."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        head, *rows = [r for r in csv.reader(f) if r]
    if head[:2] != ["run", "concentration"]:
        raise ValueError('the first two columns must be "run" and "concentration"')
    runs = sorted({r[0] for r in rows})
    conc = sorted({float(r[1]) for r in rows})
    cell = {}
    for r in rows:
        key = (r[0], float(r[1]))
        if key in cell:
            raise ValueError(f"run {key[0]}, concentration {key[1]:g} appears twice; average or select first")
        cell[key] = [float(x) for x in r[2:]]
    missing = [(a, c) for a in runs for c in conc if (a, c) not in cell]
    if missing:
        raise ValueError(f"missing combinations of run and concentration: {missing}")
    conc = conc[:lowest]
    Y = np.array([[cell[a, c] for c in conc] for a in runs])
    if not np.isfinite(Y).all():
        raise ValueError("the table contains missing or infinite values")
    return Y, conc, head[2:]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("data", nargs="?")
    a.add_argument("--levels", type=int, help="use only this number of lowest levels")
    a.add_argument("--permutations", type=int, default=999)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--shared", action="store_true", help="same permutation in all runs (runs share their solutions)")
    a.add_argument("--threshold", type=int, nargs="+", metavar="N", help="RUNS LEVELS [FEATURES] [SCALES]")
    a = a.parse_args()
    if a.threshold:
        if not 2 <= len(a.threshold) <= 4:
            raise SystemExit("--threshold needs RUNS LEVELS [FEATURES] [SCALES]")
        print(f"planning value      {planning_value(*a.threshold[:2]):.3f}")
        print(f"conservative value  {conservative_value(*a.threshold):.3f}")
    elif a.data:
        Y, conc, names = read_table(a.data, a.levels)
        for k, v in within_run_test(Y, conc, names, a.permutations, a.seed, a.shared).items():
            print(f"{k:22s}{v:.4f}" if isinstance(v, float) else f"{k:22s}{v}")
    else:
        raise SystemExit("give a data file or --threshold; see --help")
