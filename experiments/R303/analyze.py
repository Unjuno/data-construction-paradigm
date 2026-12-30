import csv
import numpy as np
import sys
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
def column(k):
    return np.array([float(r[k]) for r in rows]).reshape(512,4)
for k in ('base','shifted','hit'):
    print(k,column(k).mean(0))
d = column('base')[:,1]-column('base')[:,0]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,511)*sem(d))
print(column('pair_s')[:,0].sum(),column('restart_s')[:,0].sum())
print((d>0).sum(),(d<0).sum(),np.quantile(column('base'),[.5,.9,.99],axis=0))
