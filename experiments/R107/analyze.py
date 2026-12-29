import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,20)
assert (a['seed']==np.arange(10700,10732)[:,None]).all()
mask = a['chosen']==1
assert (mask.sum(1)==1).all() and (mask.argmax(1)==a['validation'].argmin(1)).all()
r = a['mse']
v = r[mask]
print('selected',v.mean(),'choices',mask.sum(0).reshape(4,5))
for name,base in [('uniform',r.mean(1)),('hand',r[:,12]),('a1',r[:,10:15].mean(1)),('oracle',r.min(1))]:
    d = base-v
    print(name,base.mean(),d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('b given a1',r[:,10:15].mean(0))
for k in ['train_s','search_s','refit_s','test_s','predict_s']:
    print(k,a[k][mask].sum(),a[k].sum() if k in ('refit_s','predict_s') else '')
print(a['reference_s'].max())
