import sys
import numpy as np
from scipy.stats import t

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,4)
assert (a['seed']==np.arange(9700,9732)[:,None,None]).all()
assert (a['beta']==np.array([0,1])[None,:,None]).all()
assert (a['arm']==['four','eight','adaptive','random']).all()
r = a['gap']*1e6
print(r.mean(0),r.mean((0,1)))
for i in (0,1,3):
    d = (r[:,:,i]-r[:,:,2]).mean(1)
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std() else ('tie',))
print(a['four_share'][:,:,2].mean(0),a['worlds'].mean((0,1)),a['shared_s'].sum()/4)
print('lookup, planning',a['lookup_s'].sum()/4,a['planning_s'][0,0,0])
