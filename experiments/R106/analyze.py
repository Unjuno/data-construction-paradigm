import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,4)
assert (a['seed']==np.arange(10600,10632)[:,None,None]).all()
assert (a['n']==np.array([2048,8192])[None,:,None]).all()
assert (a['arm']==['full','blind','decay','permuted']).all()
m = a['mse']
print(m.mean(0))
for n,i,j in [(0,0,1),(1,1,2),(0,1,2),(1,0,1),(1,3,2)]:
    d = m[:,n,i]-m[:,n,j]
    print(n,i,j,d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['train_s'][:,0,0].sum(),a['fit_s'].sum(),a['test_s'][:,0,0].sum(),a['predict_s'].sum(),a['reference_s'].max())
