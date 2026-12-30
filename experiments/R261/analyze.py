import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=(1,2,3)).reshape(64)
for k in a.dtype.names:
    print(k,np.unique(a[k],return_counts=True))
print(sum(a['full']>1),sum(a['pairs']>a['full']))
