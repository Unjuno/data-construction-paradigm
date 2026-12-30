import sys
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R289.run import endpoint


def probabilities(k):
    return np.exp2(-k-np.array([-1,1])*(k-4)/16)


def trial():
    locked = []
    for n in (4096,16384,65536):
        for flag in (0,1):
            for k in range(4,17):
                start = perf_counter()
                p,q = probabilities(k)*(1 if flag else .75)
                if p==q:
                    cut,tv = 0,0
                else:
                    slope = np.log1p(-q)-np.log1p(-p)
                    cut = int(n*slope/(np.log(p/q)+slope))
                    tv = binom.cdf(cut,n,q)-binom.cdf(cut,n,p)
                cost = perf_counter()-start
                start = perf_counter()
                x = np.arange(n+1)
                a,b = binom.pmf(x,n,p),binom.pmf(x,n,q)
                np.testing.assert_allclose([a.sum(),b.sum(),abs(a-b).sum()/2],
                                           [1,1,tv],rtol=0,atol=1e-11)
                locked.append([n,flag,k,cut,tv,cost,perf_counter()-start])
    gap = float(endpoint(32,1)[0]-endpoint(32,-1)[0])
    for row in locked:
        yield [*row,gap*(1-row[4])/2]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n flag k cut tv score_s audit_s risk'.split())
        out.writerows(trial())
