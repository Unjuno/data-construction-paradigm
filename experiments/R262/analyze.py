import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=range(2,6)).reshape(64,64)
for k in ('universal','size','cover'):
    ok = a[k]==1
    assert ok.any(1).all()
    print(k,np.unique(np.where(ok,a['cost'],7).min(1),return_counts=True))
