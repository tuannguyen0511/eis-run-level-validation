"""Synthetic example: writes example_data.csv and tests data with and without a relation."""
import csv
import numpy as np
from within_run import within_run_test

R, conc, F = 4, [0, 1, 5, 10, 50, 100], 60
g = np.random.default_rng(3)
f = np.linspace(0, 1, F)
smooth = np.exp(-((f[:, None] - f) / 0.15) ** 2)
noise = lambda n: g.multivariate_normal(np.zeros(F), 1e-4 * smooth + 1e-7 * np.eye(F), n)
base = 5 - 3 * f
null = base + noise(R)[:, None] + noise(R * len(conc)).reshape(R, len(conc), F)
band = np.exp(-((f - 0.5) / 0.05) ** 2)
data = null + 0.02 * (np.array(conc) / 100)[None, :, None] * band
for name, Y in (("no relation", null), ("relation added", data)):
    r = within_run_test(Y, conc, [f"ch{k}" for k in range(F)])
    M = Y.mean(0)
    print(f"{name:15s} within-run R2 {r['within_run_R2']:.3f}  5% critical value {r['critical_value_5pct']:.3f}  p {r['p']:.3f}  best feature {r['feature']}")
with open("example_data.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["run", "concentration"] + [f"ch{k}" for k in range(F)])
    for r in range(R):
        for l, c in enumerate(conc):
            w.writerow([f"run{r + 1}", c] + [f"{x:.6f}" for x in data[r, l]])
