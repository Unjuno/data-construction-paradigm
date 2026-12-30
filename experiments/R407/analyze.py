import numpy as np
import sys
x = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
for cutoff in (8,0):
    a = x[x['cutoff']==cutoff]
    assert np.array_equal(a['rep'],np.arange(10001))
    print(a[0])
    for v in (a['actual']-a['local'],a['delta7'],a['delta8']):
        print(v[0],np.quantile(v[1:],[.025,.975]))
