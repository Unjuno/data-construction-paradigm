import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,4,504)
assert (a['arm']==np.arange(4)[None,:,None]).all()
for k in ('joint','marginal','fine','original','mass'):
    print(k,a[k].mean((0,2)))
print('absolute mass error',np.abs(a['original']-a['mass']).mean((0,2)))
v = ((a['joint'][:,0]+a['fine'][:,0])/2-a['joint'][:,1]).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
print(a['generation'][:,0,0].sum(),a['training'][:,0,0].sum(),a['common'][:,:,0].sum(),a['search'][:,:,0].sum())
