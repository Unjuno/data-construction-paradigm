import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=range(1,6)).reshape(64)
for k in a.dtype.names:
    print(k,a[k].mean(),a[k][[0,-1]],np.unique(a[k],return_counts=True))
print(a['dual'].mean()/a['two'].mean())
