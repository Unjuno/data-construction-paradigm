import sys
import csv
import numpy as np
from scipy.stats import t,sem
from collections import Counter
with open(sys.argv[1]) as f:
    data = list(csv.DictReader(f))
assert len(data)==1280
for n in (128,512,2048,8192,32768):
    rows = [r for r in data if int(r['n'])==n]
    assert len(set(r['seed'] for r in rows))==256
    v = np.array([int(r['loss6'])-int(r['loss5']) for r in rows])/77309411328
    print(n,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v),
          (v>0).sum(),(v<0).sum(),[Counter(r[k] for r in rows).most_common(1) for k in ('code5','code6')])
