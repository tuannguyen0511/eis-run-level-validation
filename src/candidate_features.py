"""Step 4: the 1,312,500 candidate features of every droplet.

Usage: python src/candidate_features.py
Six quantities (|Z|, Re Z, Im Z, G, B, phase) at every fourth of 1000 frequencies give 1500 channels. The candidates are
the channels, the 1,124,250 ratios of two channels and the 186,750 differences between two frequencies of the same
quantity. They are computed for each kept sweep and averaged over the sweeps of a droplet.
Writes data/feature_cache.npy (droplets x candidates, 8 bytes each) and data/droplet_order.csv (its rows).
"""
import numpy as np
import pandas as pd

from config import DATA

ORDER = ["Z_ohm", "Re_ohm", "Im_ohm", "G_S", "B_S", "phase_deg"]


def main():
    q = pd.read_csv(DATA / "qc_final.csv")
    m = pd.read_csv(DATA / "droplets.csv").sort_values("droplet_id").reset_index(drop=True)
    d = np.load(DATA / "spectra.npz")
    names = list(d["features"].astype(str))
    ch = d["scan_spectra"][:, [names.index(k) for k in ORDER], ::4].reshape(len(q), 1500)
    a, b = np.triu_indices(1500, 1)
    same = a // 250 == b // 250
    out = np.lib.format.open_memmap(DATA / "feature_cache.npy", mode="w+", dtype=float, shape=(len(m), 1500 + len(a) + int(same.sum())))
    with np.errstate(divide="ignore", invalid="ignore"):
        for r, name in enumerate(m.droplet_id):
            x = ch[q.spectrum_index[(q.droplet_id == name) & q.qc_keep]]
            out[r] = np.concatenate([x, x[:, a] / x[:, b], x[:, a[same]] - x[:, b[same]]], 1).mean(0)
    out.flush()
    m[["droplet_id", "exp", "run", "code", "extra"]].to_csv(DATA / "droplet_order.csv", index=False)
    print(out.shape)


if __name__ == "__main__":
    main()
