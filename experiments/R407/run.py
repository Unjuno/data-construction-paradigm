import csv
import sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np

def trial():
    with open(Path(__file__).resolve().parents[1]/'R406/paired.csv') as f:
        rows = list(csv.DictReader(f))
    assert [(int(r['seed']),int(r['distance']),int(r['j'])) for r in rows]==[(s,d,j) for s in range(406000,406256) for d in (7,8) for j in range(4,9)]
    gain = np.array([float(F(r['raw'])-F(r['half'])) for r in rows]).reshape(256,2,5)
    score = np.array([float(F(r['score'])) for r in rows]).reshape(256,2,5)
    rng = np.random.default_rng(407000)
    for start in range(0,10001,100):
        idx = rng.integers(256,size=(min(100,10001-start),256))
        if not start:
            idx[0] = np.arange(256)
        g = gain[idx]
        for cutoff,key in [(8,'margin'),(0,'original')]:
            use = score[idx]>cutoff
            if not start:
                assert np.array_equal((g[0]*use[0]).ravel(),[float(F(r[key])) for r in rows])
            obs = (g*use).mean(1)
            local = g.mean(1)*use.mean(1)
            distance = g.mean((1,3))*use.mean((1,3))
            global_mean = g.mean((1,2,3))*use.mean((1,2,3))
            for i in range(len(idx)):
                yield [start+i,cutoff,obs[i].mean(),local[i].mean(),distance[i].mean(),global_mean[i],
                       *(obs[i]-local[i]).mean(1)]

if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep cutoff actual local distance global_mean delta7 delta8'.split())
        out.writerows(trial())
