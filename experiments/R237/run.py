import csv
import sys
from itertools import combinations
from time import perf_counter
from pathlib import Path
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np

PAIRS = list(combinations(range(4),2))


def accuracy(p,maps,pairs,cuts):
    q = (p@maps)@np.eye(4)[pairs].sum(1).T
    assert q.min()>=0 and q.max()<1+1e-12
    cdf = bdtr(np.maximum(cuts,0),32,q.clip(0,1)[...,None])
    cdf[...,cuts<0] = 0
    local,glob = cdf.reshape(len(maps),6,2,9,len(pairs),len(cuts)).mean((0,1,3))
    return (1-local+glob)/2


def trial():
    src = laws(12,.6)
    locked = []
    for seed in range(23700,23764):
        start = perf_counter()
        codes,_ = menu(seed,1)
        unique = {}
        for row in codes:
            unique.setdefault((row[:,None]==row).tobytes(),row)
        assert len(unique)>=64
        maps = np.eye(4)[list(unique.values())[:64]]
        cuts = np.arange(-1,33)
        a = accuracy(src,maps[:32],[(1,2)],cuts)[0]
        np.testing.assert_allclose(a[[0,-1]],.5)
        j = a.argmax()
        locked.append((seed,cuts[j],a[j],perf_counter()-start,maps[32:]))
    for rho in (.35,.85):
        target = laws(32,rho)
        for seed,k,source,train,maps in locked:
            start = perf_counter()
            a = accuracy(target,maps,PAIRS,np.array([k]))[:,0]
            yield [rho,seed,k,source,train,a[3],a[2],a.mean(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed cut source train_s known wrong hidden audit_s'.split())
        out.writerows(trial())
