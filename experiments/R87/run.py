from pathlib import Path
from time import perf_counter
import csv
import sys
import numpy as np
from scipy.stats import binom

RATES = np.array([.05,.50])


def posterior_variance(n,likelihood=RATES,missing=None):
    p = .5+np.arange(-4,5)/64
    absent = ((p*p+(1-p)**2)**32).mean() if missing is None else missing
    total = mass = 0.
    for m in range(n+1):
        # Count absent episodes to preserve tiny probabilities.
        prob = binom.pmf(n-m,n,absent)
        joint = .5*prob*binom.pmf(np.arange(m+1)[:,None],m,likelihood)
        z = joint.sum(1)
        mass += z.sum()
        mean = np.divide(joint@RATES,z,out=np.zeros_like(z),where=z>0)
        total += (joint*(RATES-mean[:,None])**2).sum()
    assert abs(mass-1)<1e-10
    return total


def trial():
    start = perf_counter()
    source = np.genfromtxt(Path(__file__).parents[1]/'R85/calibration.csv',delimiter=',',names=True)
    for n in (0,1,4,16,64):
        variance = posterior_variance(n)
        for r in (1,2,3,4,6,8):
            block = source[source['ratio']==r]
            for k in ('weight','supplied','zero'):
                assert len(block)==192 and np.ptp(block[k])==0
            w = block['weight'][0]
            drift = block['supplied'][0]-w*.275*.725
            low,high = drift+w*RATES*(1-RATES)
            known = (low+high)/2
            gap = w*variance
            if n==0:
                assert abs(known+gap-block['supplied'][0])<1e-12
            yield [n,r,64*n,w,variance,block['zero'][0],low,high,known,gap,known+gap,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('labels ratio transitions weight variance zero low high known gap risk cumulative_s'.split())
        out.writerows(trial())
