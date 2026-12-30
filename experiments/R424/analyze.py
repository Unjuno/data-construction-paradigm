import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(2048,2,4)
assert (a['seed']==np.arange(424000,426048)[:,None,None]).all()
assert (a['mode']==np.arange(4)).all()
assert (a['choice'][:,0]==a['choice'][:,1]).all()
print('alignment',(a['choice']==a['mode']).mean())
def risk(k):
    return abs(a[k]-a['truth']).mean((1,2))
for k in ('single','adaptive','double'):
    print(k,risk(k).mean())
for v in (risk('single')-risk('adaptive'),risk('adaptive')-risk('double')):
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,2047))
