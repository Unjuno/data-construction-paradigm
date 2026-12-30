import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(729)
for j in range(3):
    b = a[a['drop']==j]
    print(j,len(b),*[b[k].mean() for k in ('tv','parity','ends','reduced')])
