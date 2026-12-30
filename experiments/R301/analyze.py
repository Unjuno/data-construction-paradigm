import csv
import numpy as np
import sys
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
def column(k):
    return np.array([float(r[k]) for r in rows]).reshape(64,3)
for k in ('base','shifted','corrected'):
    print(k,column(k).mean(0))
d = column('base')[:,0]-column('base')[:,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(column('gen_s')[:,0].sum(),column('search_s')[:,0].sum())
