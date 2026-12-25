"""Within-run test on one calibration of the public Raman data (https://doi.org/10.5281/zenodo.3572359).

  python raman_example.py ILSdata.csv P01 "cAg@785" 5
"""
import csv
import sys
import numpy as np
from within_run import within_run_test

path, lab, method, L = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
with open(path, encoding="utf-8") as f:
    head, *rows = csv.reader(f)
C = {n: head.index(n) for n in ("labcode", "conc", "batch", "method", "sample")}
cell, conc = {}, {}
for r in rows:
    if r[C["labcode"]] == lab and r[C["method"]] == method and r[C["sample"]].startswith("C"):
        cell.setdefault((r[C["batch"]], r[C["sample"]]), []).append([float(x) if x not in ("NA", "") else np.nan for x in r[9:]])
        conc[r[C["sample"]]] = float(r[C["conc"]])
if not cell:
    raise SystemExit("no spectra for this laboratory and method")
levels = sorted(conc, key=conc.get)[:L]
Y = np.array([[np.median(cell[b, s], 0) for s in levels] for b in sorted({k[0] for k in cell})])
keep = np.isfinite(Y).all((0, 1))
for k, v in within_run_test(Y[:, :, keep], [conc[s] for s in levels], np.array(head[9:])[keep]).items():
    print(f"{k:22s}{v:.4f}" if isinstance(v, float) else f"{k:22s}{v}")
