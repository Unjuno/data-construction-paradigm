import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=(4,6,7)).reshape(64,90)
for k in a.dtype.names:
    print(k,np.unique(a[k],return_counts=True),a[k].mean())
print((a['sequential']<a['conditional']).sum())
