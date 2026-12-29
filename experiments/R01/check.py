import numpy as np
import csv
exec(open('run.py').read().split('rows=[]')[0])
for name,delta in [('linear',12*V[n:,:2]),('difference',12*D[n:,:2])]:
    err=np.linalg.norm(test-delta,axis=1)
    print(name,err.mean(),err[flag].mean(),err[~flag].mean())
rows=list(csv.reader(open('curves.csv')))[1:]
assert len(rows)==420
def scores(mode,t):
    return np.array([float(r[3]) for r in rows if r[1]==mode and int(r[2])==t])
for t in [50,100,200,400,600]:
    a=100*(1-scores('difference',t)/scores('history',t))
    print(t,a.min(),np.median(a),a.max())
