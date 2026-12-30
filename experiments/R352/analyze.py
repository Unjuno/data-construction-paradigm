import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,3,504)
assert (a['arm']==np.arange(3)[None,:,None]).all()
for k in ('seed','gap','shift','rep','sign'):
    assert (a[k]==a[k][:,:1]).all()
for k in ('joint','marginal','jo','mo'):
    print(k,a[k].mean((0,2)))
for v in (a['marginal'][:,1]-a['joint'][:,1],a['joint'][:,0]-a['joint'][:,1]):
    v = v.mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,7)*sem(v))
for g in np.unique(a['gap']):
    print(g,a['joint'][a['gap']==g].reshape(8,3,-1).mean((0,2)))
print(a['generation'][:,0,0].sum(),a['training'][:,0,0].sum(),a['common'][:,:,0].sum(0),a['search'][:,:,0].sum(0))
