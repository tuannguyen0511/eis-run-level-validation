"""Read the published impedance spectra (https://doi.org/10.17863/CAM.115876, CC BY 4.0) without unpacking the archives.
Usage: python src/read_cambridge.py anion_comparison.zip nonionic_contaminants.zip
Writes data/external_spectra.npz and prints the agreement of repeated injections. No concentration is used.
"""
import zipfile
import re
import sys
import datetime as dt
import numpy as np
from config import DATA
FMT = '%d-%b-%Y %I:%M:%S.%f %p'


def spec(Z, n):
    L = Z.read(n).decode('ascii').splitlines()
    assert L[5] == 'frequency[Hz],Re[Ohm],Im[Ohm]' and L[2] == 'Offset: 0.0V'
    a = np.array([[float(x) for x in l.split(',')] for l in L[6:]])
    assert a.shape == (2048, 3) and np.isfinite(a).all()
    return (dt.datetime.strptime(re.sub(':(\\d{3}) ([AP]M)$', '.\\1 \\2', L[4]), FMT).timestamp(), L[3].split('1910 ')[1], a)


Z = zipfile.ZipFile(sys.argv[1])
A = []
for n in Z.namelist():
    if n.endswith('.spec'):
        c, s, _ = n.split('/', 2)
        t, ch, a = spec(Z, n)
        A.append((t, ('NaCl', 'NaLac').index(s), float(c), ('25 23', '21 19', '17 15').index(ch), a))
Z = zipfile.ZipFile(sys.argv[2])
B = []
for n in Z.namelist():
    if n.endswith('.spec'):
        c, g, e, _ = n.split('/', 3)
        t, ch, a = spec(Z, n)
        B.append((t, float(c.split()[0]), float(g.split()[0]), int(e.split()[1]) - 1, a))
A.sort(key=lambda r: r[0])
B.sort(key=lambda r: r[0])
f = A[0][4][:, 0]
assert all((np.array_equal(r[4][:, 0], f) for r in A + B))
o = {'f': f}
for k, q in (('a', A), ('b', B)):
    z = np.array([r[4][:, 1] + 1j * r[4][:, 2] for r in q])
    o[k + '_t'], o[k + '_x'], o[k + '_y'], o[k + '_e'] = (np.array([r[i] for r in q], float) for i in range(4))
    o[k + '_logz'], o[k + '_ph'] = (np.log10(abs(z)), np.degrees(np.angle(z)))
    print(k, z.shape, 'smallest real part', z.real.min().round(2), 'share with Re<=0', (z.real <= 0).mean(), 'phase range', o[k + '_ph'].min().round(1), o[k + '_ph'].max().round(1))
np.savez(DATA / 'external_spectra.npz', **o)
# repeats: refilled channel, same solution. Largest deviation from the median of the cell, in log10|Z| and degrees, 10 kHz to 20 MHz
m = (f > f[0]) & (f < 20000000.0)
for k in 'ab':
    key = np.c_[o[k + '_x'], o[k + '_y'], o[k + '_e']]
    u, i = np.unique(key, axis=0, return_inverse=True)
    i = i.ravel()
    r = []
    for c in range(len(u)):
        j = np.flatnonzero(i == c)
        l, p = (o[k + '_logz'][j][:, m], o[k + '_ph'][j][:, m])
        d = abs(l - np.median(l, 0)).max(1)
        r.append((d.max(), abs(p - np.median(p, 0)).max(), len(j), c))
    r = np.array(r)
    print(k, len(u), 'cells, repeats per cell', np.unique(r[:, 2], return_counts=True), '| largest deviation of a repeat, log10|Z|: median', np.median(r[:, 0]).round(4), '90%', np.quantile(r[:, 0], 0.9).round(4), 'max', r[:, 0].max().round(4), '| phase: median', np.median(r[:, 1]).round(2), 'max', r[:, 1].max().round(2))
    print('   six largest (log10|Z|, degrees):', [(round(a, 3), round(b, 1)) for a, b, _, _ in sorted(r.tolist(), reverse=True)[:6]])
