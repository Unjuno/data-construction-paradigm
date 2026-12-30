import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert len(a)==25
r, = a[a['chosen']==1]
print(r)
print('gains',*[1e9*(x-r['adaptive']) for x in [a['adaptive'][12],min(r['four'],r['eight']),r['none']]])
