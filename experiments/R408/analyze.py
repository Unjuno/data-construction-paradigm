import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [tuple(int(r[k]) for k in ('seed','distance','j','rep')) for r in rows]==[(s,d,j,i) for s in range(408000,408128) for d in (7,8) for j in range(4,9) for i in range(2)]
score = np.array([float(F(r['score'])) for r in rows]).reshape(128,2,5,2)
gain = np.array([float(F(r['raw'])-F(r['half'])) for r in rows]).reshape(score.shape)
for cutoff in (8,0):
    own = score>cutoff
    other = own[...,::-1]
    assert (own.sum(-1)==other.sum(-1)).all()
    v = ((own*gain)-(other*gain)).mean((1,2,3))
    print(cutoff,(own*gain).mean(),(other*gain).mean(),(own!=other).mean(),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(v))
