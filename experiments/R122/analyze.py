import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(4,255)
assert (a['id']==np.arange(1,256)).all()
for r in a:
    e, = r[r['equality']==1]
    best = r[r['hit'].argmin()]
    print(e,best,'uniform',r['hit'].mean(),'gap',e['hit']-best['hit'])
print(a['cumulative_s'][:,-1].sum())
