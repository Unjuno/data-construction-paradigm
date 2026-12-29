import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,3,2)
assert (a['seed']==np.arange(13700,13732)[:,None,None]).all()
assert (a['arm']==np.array(['joint','time','random'])[None,:,None]).all()
assert (a['views']==[16,64]).all()
for k in ('bayes','excess','total'):
    print(k,a[k].mean(0))
    for j in range(2 if k=='bayes' else 1):
        d = a[k][:,1,j]-a[k][:,0,j]
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['training_s'].max(),a['cumulative_s'][:,:,-1].sum())
