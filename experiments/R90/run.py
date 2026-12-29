from pathlib import Path
from time import perf_counter
from scipy.stats import binom
from scipy.fft import rfft,irfft,next_fast_len
import numpy as np
import sys
import csv


def law(b,length):
    p = .5+np.arange(-4,5)/64
    chance = 1-(p*p+(1-p)**2)**length
    out = {}
    for h in range(b+1):
        prob = binom.pmf(h,b,chance).mean()
        for u in range(h+1):
            v = binom.pmf(u,h,[.05,.95,.5])
            out[h,u] = prob*np.array([v[:2].mean(),v[2]])
    np.testing.assert_allclose(sum(out.values()),1,atol=1e-12,rtol=0)
    return out


def estimate(dist,n,step):
    x,y = np.array(list(dist.values())).T
    loc = np.rint(np.log(x/y)/step).astype(int)
    # Tilt by geometric mean to avoid cancellation near the likelihood boundary.
    mass = np.bincount(loc-loc.min(),weights=np.sqrt(x*y))
    length = n*(len(mass)-1)+1
    size = next_fast_len(length)
    weights = irfft(rfft(mass,size)**n,size)[:length]
    assert abs(weights.sum()/mass.sum()**n-1)<1e-10
    logratio = (np.arange(length)+n*loc.min())*step
    return .45**2/4*(weights/np.cosh(logratio/2)).sum()


if __name__=='__main__':
    start = perf_counter()
    prev = np.genfromtxt(Path(__file__).parents[1]/'R87/gap.csv',delimiter=',',names=True)
    controls = np.genfromtxt(Path(__file__).parents[1]/'R89/blocks.csv',delimiter=',',names=True)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('blocks step lattice_factor gap disjoint resets cumulative_s'.split())
        for b in (16,32):
            law_b = law(b,32//b)
            for step in (.02,.005,.001):
                gap = estimate(law_b,16,step)*prev['weight'].mean()
                out.writerow([b,step,np.exp(4*step),gap,controls['gap'][controls['blocks']==b][0],
                              16*(b-1),perf_counter()-start])
