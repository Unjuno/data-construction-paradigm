from pathlib import Path
from time import perf_counter
import sys
import csv
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R88.run import np,RATES


def eligible(blocks,length):
    p = .5+np.arange(-4,5)/64
    q = (1-(p*p+(1-p)**2)**length)**2
    return binom.pmf(np.arange(blocks//2+1)[:,None],blocks//2,q).mean(1)


def integrate(blocks,n=16):
    per = eligible(blocks,32//blocks)
    counts = np.ones(1)
    for _ in range(n):
        counts = np.convolve(counts,per)
    rate = 2*RATES*(1-RATES)
    total = mass = 0.
    for m,w in enumerate(counts):
        joint = .5*binom.pmf(np.arange(m+1)[:,None],m,rate)
        z = joint.sum(1)
        mass += w*z.sum()
        mu = np.divide(joint@RATES,z,out=np.zeros_like(z),where=z>0)
        total += w*(joint*(RATES-mu[:,None])**2).sum()
    assert abs(mass-1)<1e-10
    return counts@np.arange(len(counts)),total


if __name__=='__main__':
    start = perf_counter()
    prev = np.genfromtxt(Path(__file__).parents[1]/'R87/gap.csv',delimiter=',',names=True)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('blocks pairs_per_block transitions reads resets comparisons variance gap cumulative_s'.split())
        for b in (2,4,8,16,32):
            m,v = integrate(b)
            out.writerow([b,32//b,1024,1024,16*(b-1),m,v,v*prev['weight'].mean(),perf_counter()-start])
