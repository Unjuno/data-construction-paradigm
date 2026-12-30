import numpy as np
from pathlib import Path
import sys
import csv

def exchange(a):
    risks = np.stack([a[k] for k in 'abcde'], axis=1)
    r = risks[:,a['chosen'].astype(int)]
    assert np.array_equal(r.diagonal(), a['learned'])
    assert np.allclose(r.mean(1), a['marginal'], atol=1e-12, rtol=0)
    g = np.equal.outer(a['gap'],a['gap'])
    d = np.equal.outer(a['shift'],a['shift'])
    out = []
    for mask, n in zip([g|~g,g,d,g&d], [251,35,27,3]):
        np.fill_diagonal(mask, False)
        assert (mask.sum(1)==n).all()
        out.append((mask*r).sum(1)/n)
    return np.stack(out, axis=1)

if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'R330/conditional.csv'
    data = np.genfromtxt(path, names=True, delimiter=',').reshape(16,252)
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep learned global same_gap same_shift both'.split())
        for a in data:
            assert np.unique(a['seed']).size==1
            for row, vals in zip(a, exchange(a)):
                out.writerow([*map(int,row.tolist()[:4]),row['learned'],*vals])
