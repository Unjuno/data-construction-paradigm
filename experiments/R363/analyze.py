import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,4,504)
assert (a['arm']==np.array([0,1,0,1])[None,:,None]).all()
assert (a['matched']==np.array([0,0,1,1])[None,:,None]).all()
for k in ('seed','gap','shift','rep','sign'):
    assert (a[k]==a[k][:,:1]).all()
for k in ('joint','marginal'):
    print(k,a[k].mean((0,2)))
j = a['joint']
for v in (j[:,0]-j[:,1],j[:,1]-j[:,3]):
    v = v.mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,7)*sem(v))
print(a['generation'][:,0,0].sum(),a['training'][:,::2,0].sum(0),a['common'][:,:,0].sum(),a['search'][:,:,0].sum())
