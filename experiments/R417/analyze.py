import sys
import numpy as np
from scipy.stats import binom, sem, t

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(2,2,1024)
assert (a['seed']==np.arange(417000,418024)).all()
assert (a['n']==np.array([16,64])[:,None,None]).all()
assert np.allclose(a['p'],np.array([.45,.55])[:,None])


def risk(key):
    return abs(a[key]-a['truth']).mean(1)


for key in ('binary','candidate','raw','pool'):
    print(key,risk(key).mean(1))
for i,n in enumerate((16,64)):
    m = np.arange(4*n+1)
    wrong = binom.cdf((m-1)//2,m,.55)+.5*binom.pmf(m/2,m,.55)
    gap = abs(np.diff(a['truth'][i,:,0])).item()
    expected = gap*(binom.pmf(m,4*n,.75)@wrong)
    print('exact',expected)
    assert abs(risk('candidate')[i].mean()-expected)<5*sem(risk('candidate')[i])
    v = risk('binary')[i]-risk(('candidate','pool')[i])[i]
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,1023))
