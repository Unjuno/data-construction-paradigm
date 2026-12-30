import sys
import csv
from time import perf_counter
import numpy as np


def lograte(k,a,d):
    return (3*a-d*(k-4))/16


def endpoint(a,d):
    p = np.minimum(1,np.exp2(lograte(32,a,d)-32))
    with np.errstate(divide='ignore'):
        return 1+.75*np.expm1(2**32*np.log1p(-p))


def sample(rng,k,n,a,d):
    x = rng.binomial(n,.75*np.exp2(lograte(k,a,d)-k))
    return k+np.log2((x+.5)/((n+1)*.75))


def invert(k,u,v):
    return 16*u/3,16*(u-v)/(k-4)


def trial():
    for seed in range(30100,30164):
        rng = np.random.default_rng(seed)
        a,d = rng.uniform(-1,1,(2,1024))
        y = endpoint(a,d)
        for k in (7,9):
            np.testing.assert_allclose(invert(k,lograte(4,a,d),lograte(k,a,d)),[a,d],atol=1e-13)
        start = perf_counter()
        u,v,w,z = [sample(rng,k,n,a,d) for k,n in
                   ((4,32768),(7,32768),(9,32768),(7,65536))]
        gen = perf_counter()-start
        start = perf_counter()
        results = []
        for k,x,b in ((7,u,v),(9,u,w),(7,np.zeros_like(z),z)):
            aa,dd = invert(k,x,b)
            for pred in (endpoint(aa,dd),endpoint(aa.clip(-1,1),dd.clip(-1,1))):
                results.append(abs(pred-y).mean())
        yield [seed,*results,gen,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed raw47 clip47 raw49 clip49 raw7 clip7 gen_s infer_s'.split())
        out.writerows(trial())
