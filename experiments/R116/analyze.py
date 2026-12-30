import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==264
for n in (9,33,129,257):
    block = a[a['points']==n]
    print(n,block['grid_s'].max(),block[0]['mae']-block[1]['mae'])
    x = block[2:].reshape(32,2)
    assert (x['seed']==np.arange(11400,11432)[:,None]).all()
    assert (x['arm']==['parity','learn']).all()
    for k,i in [('mse',0),('mae',1)]:
        d = x[k][:,i]-x[k][:,1-i]
        print(k,x[k].mean(0),d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max())
