import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==12
for row in a[a['step']==.00025]:
    print(row['blocks'],row['decoder'],*(row[k]*1e6 for k in ('lower','gap','upper')))
print(a[-1]['cumulative_s'])
print('TV',a['tv_low'][::4],a['tv_high'][::4])
