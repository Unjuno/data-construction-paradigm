import csv
import sys
import numpy as np
from scipy.stats import t


def read(path):
    data = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = r['source'],r['target'],int(r['shots'])
            group = data.setdefault(key,{})
            seed = int(r['seed'])
            assert seed not in group
            group[seed] = float(r['mse'])
    seeds = sorted(next(iter(data.values())))
    assert all(sorted(g)==seeds for g in data.values())
    return {k:np.array([g[s] for s in seeds]) for k,g in data.items()}


def ci(a):
    d = t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return np.round([a.mean(),a.mean()-d,a.mean()+d],5)


if __name__ == '__main__':
    m = read(sys.argv[1])
    targets = sorted({k[1] for k in m})
    for n in (16,64):
        print(n,*targets)
        for s in sorted({k[0] for k in m}):
            print(s,*[round(float(m[s,k,n].mean()),4) for k in targets])
        print('gain velocity to strain',ci(m['random','strain',n]-m['velocity','strain',n]))
