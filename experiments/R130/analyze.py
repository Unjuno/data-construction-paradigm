import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,4,6)
assert (a['seed']==np.arange(12800,12832)[:,None,None,None]).all()
assert (a['grid']==np.array([2,17,33,0])[None,None,:,None]).all()
assert (a['rho']==[0,.15,.27,.3,.45,.6]).all()
r = a['mse'].mean(1)
print(r.mean(0))
d = r[:,0,3]-r[:,1,3]
print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('sensitivity',np.max(abs(r[:,1]-r[:,2])))
print(a['training_s'].max(),a['predict_s'][:,:,:,0].sum((0,1)),a['audit_s'].sum())
