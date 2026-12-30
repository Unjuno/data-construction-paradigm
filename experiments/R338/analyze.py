import sys
import numpy as np
from scipy.stats import t,sem


def interval(v):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,11)*sem(v))


a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
assert np.array_equal(a['seed'][:,0],np.arange(338000,338012))
base = (a['left']+a['right'])/2
delta = (a['left']-a['right'])/2
print('balanced',base.mean())
for k in ['rule','raw','centered']:
    print(k,(base-delta*a[k]).mean(),(delta*a[k]).mean(),(1+a[k]*a['sign']).mean()/2)
wrap = np.stack([a['wrapL'],a['wrapR']]).astype(bool)
print('crossings',wrap.sum(),wrap.size)
rates = []
for k in ['raw','centered']:
    flip = np.stack([a[k+s]!=a[k] for s in 'LR'])
    print(k,flip.mean(),flip[~wrap].mean(),flip[wrap].mean())
    rates.append(flip.mean((0,2)))
assert np.all(a['rule'][:,::2]==-a['rule'][:,1::2])
interval(((a['centered']-a['raw'])*delta).mean(1))
interval(rates[0]-rates[1])
print(a['reads'].mean(),[float(a[k][:,0].sum()) for k in a.dtype.names[-5:]])
