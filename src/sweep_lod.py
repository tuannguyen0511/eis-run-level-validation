"""LOD after a search with the time order of the sweeps as the known relation; reference: the same feature in the droplets of the other runs.
Usage: python src/sweep_lod.py SETS
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import engine
import lod
import noise_and_tests as S
from config import DATA, OUT
from engine import D, NF
from sim_tools import channels as chan, one
ARGS = sys.argv[1:]
import model as Q
N = int(ARGS[0])
q = pd.read_csv(DATA / 'qc_final.csv')
q = q[~q.extra]
q['t'] = pd.to_datetime(q.time)
q = q.sort_values(['droplet_id', 't'], kind='stable')
gr = q.groupby('droplet_id', sort=False)
full = [k for k, v in gr if len(v) == 5 and v.qc_keep.all()]
Y = S.t(np.array([Q.L[gr.get_group(k).spectrum_index.to_numpy()] for k in full]))
RUN = np.array([gr.get_group(k).run.iloc[0] + '|' + gr.get_group(k).exp.iloc[0] for k in full])
ur = pd.unique(RUN)
c = torch.arange(5, device=D, dtype=torch.float64)
CH = chan(Y)
print(len(full), 'droplets', len(ur), 'runs')
rows = []
for R in (3, 5, 8):
    rng = np.random.default_rng(20261224 + R)
    t0 = time.time()
    for d in range(N):
        us = rng.choice(ur, R, replace=False)
        pick = [rng.choice(np.flatnonzero(RUN == u)) for u in us]
        rest = np.flatnonzero(~np.isin(RUN, us))
        e = lod.estimates(S.feats(Y[pick]), c, ('U', 'W'))
        ch = CH.reshape(len(full), 5, 1500)[rest].reshape(-1, 1500)
        for rule, j in (('U', 0), ('W', 2), ('W', 0)):
            v = e[rule]
            st = lod.Fold(one(ch, v['k']).reshape(len(rest), 5, 1), c)
            s = st.stats(list(range(len(rest))))
            rows.append(dict(R=R, data=d, rule=rule, lod='biw'[j], k=v['k'], ok=v['ok'], app=v['app'][j], fix=v['fix'][j], held=v['held'][j], true=float(s[j][0]), same_sign=float((st.b[:, 0] * s[4][0] > 0).double().mean()), n=len(rest)))
    print(R, f'{time.time() - t0:.0f}s', flush=True)
pd.DataFrame(rows).to_csv(OUT / 'sweep_lod.csv', index=False)
