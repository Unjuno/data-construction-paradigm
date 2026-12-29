import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==26
r, = a[a['selected']==1]
worst = max(r['matched'],r['upper'])
print(r)
print('gain vs baseline, none, tuned zero',1e9*(np.array([r['baseline'],a['upper'][0],
      a['upper'][a['cutoff']=='0.0'].item()])-worst))
print('endpoint certificate residual',worst-min(a['upper']))
