import csv
import sys
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.special import betaincinv
from scipy.stats import binom


def enumerate_paths(L,k):
    n = L*L
    up,down = 4*L+k,4*L-k
    weights = [up**j*down**(n-j) for j in range(n+1)]
    total = 0
    for path in range(1<<n):
        pos = 0
        for i in range(n):
            pos += 1 if (path>>i)&1 else -1
            if pos==L:
                total += weights[path.bit_count()]
                break
    return total


@lru_cache(None)
def survivor_counts(L):
    # Count surviving paths by number of up steps, independent of drift.
    counts = [1]
    for step in range(1,L*L+1):
        counts = [a+b for a,b in zip([0]+counts,counts+[0])]
        if 2*(len(counts)-1)-step>=L:
            counts.pop()
    return tuple(counts)


def oracle(L,k):
    n = L*L
    up,down = 4*L+k,4*L-k
    den = (8*L)**n
    alive = sum(c*up**j*down**(n-j) for j,c in enumerate(survivor_counts(L)))
    return den-alive,den


def predict(L,p):
    # Reflect the prefix through its first hit. Paths ending below the barrier
    # with j ups that hit have multiplicity C(n,j-L).
    if p==0 or p==1:
        return float(p)
    n = L*L
    cutoff = (n+L+1)//2
    j = np.arange(L,cutoff)
    tail = binom.sf(cutoff-1,n,p)
    reflected = binom.logpmf(j-L,n,p)+L*(np.log(p)-np.log1p(-p))
    return float(tail+np.exp(reflected).sum())


def trial(seed,L,rng):
    k = int(rng.integers(-4,5))
    start = perf_counter()
    up = rng.random((16*L,L)) < .5+k/(8*L)
    endpoint = 2*up.sum(1)-L
    generation = perf_counter()-start
    cases = [('all',lambda:up.mean(),L),('endpoint',lambda:(endpoint+L).sum()/(2*up.size),L.bit_length()),
             ('first',lambda:up[:,0].mean(),1),
             ('direction',lambda:betaincinv(L//2+1,L//2,(endpoint>0).mean()),1),
             ('zero_drift',lambda:.5,0)]
    results = []
    for method,estimator,bits in cases:
        start = perf_counter()
        p = estimator()
        fitting = perf_counter()-start
        start = perf_counter()
        pred = predict(L,p)
        elapsed = perf_counter()-start
        results.append([method,bits*len(up),p,pred,fitting,elapsed])
    assert results[0][2]==results[1][2]
    start = perf_counter()
    num,den = oracle(L,k)
    truth = num/den
    ref = perf_counter()-start
    for row in results:
        yield [seed,L,k,*row,truth,abs(row[3]-truth),generation,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L k method bits rate prediction fit_s inference_s truth error generation_s oracle_s'.split())
        for seed in range(4900,4932):
            rng = np.random.default_rng(seed)
            for L in (4,8,16,32):
                out.writerows(trial(seed,L,rng))
