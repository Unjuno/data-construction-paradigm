import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=range(1,5)).reshape(729)
for k in ('corr','raw','assignment'):
    print(k,np.unique(a[k],return_counts=True))
x = a['tv']/(507/32768)
print(x.min(),x.mean(),x.max())
for k in np.unique(a['corr']):
    print(k,x[a['corr']==k].mean())
