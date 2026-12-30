import numpy as np
import sys
from scipy.stats import t
x = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=(0,1,2,*range(4,14))).reshape(33,3,2)
a = x[:-1]
assert (a['seed']==np.arange(13400,13432)[:,None,None]).all()
assert (x['L']==np.array([4,8,16])[None,:,None]).all()
assert (x['arm']==['raw','even']).all()
for k in ('tv','even','mse','drift','law'):
    print(k,a[k].mean(0),x[k][-1])
v = a['tv']
for d in (v[:,1,0]-v[:,0,0],v[:,0,1]-v[:,0,0]):
    print(d.mean(),t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if np.ptp(d)>0 else 'constant')
print(x['shared_s'].sum()/2,x['audit_s'].sum())
