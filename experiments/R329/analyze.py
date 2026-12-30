import numpy as np
from scipy.stats import t
import sys

a = np.genfromtxt(sys.argv[1], names=True, delimiter=',').reshape(16,7,9,4)
for k in 'learned t1 t2 t3 t4'.split():
    print(k, a[k].mean(), a[k].mean((0,2,3)))
v = ((a['t1']+a['learned'])/2-a['t3']).mean((1,2,3))
print(v.mean(), t.interval(.95,15,loc=v.mean(),scale=v.std(ddof=1)/4))
print('count seconds', a['count_s'].sum(), 'switches', np.isin(a['count'],[1,2]).sum())
