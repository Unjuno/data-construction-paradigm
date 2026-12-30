import sys
import numpy as np
from scipy.stats import t

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,6)
assert (a['seed']==np.arange(8500,8564)[:,None,None]).all()
assert (a['size']==np.array([8,64,512])[None,:,None]).all()
for block in a.transpose(1,0,2):
    d = (block['zero']-block['target']).mean(1)*1e6
    print(block['size'][0,0],d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8),sum(d<0))
print(a[0,0,0])
