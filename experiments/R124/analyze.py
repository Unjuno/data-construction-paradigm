import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
for n in (64,256):
    r = a[a['budget']==n]
    s, = r[r['selected']==1]
    o, = r[r['oracle']==1]
    print(s,o,'gain',o['single']-o['target'],'regret',s['target']-o['target'])
