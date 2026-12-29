import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(14)).reshape(64,2,19)
assert (a['seed']==np.arange(14200,14264)[:,None,None]).all()
assert (a['altered']==np.array([0,1])[None,:,None]).all()
assert (a['arm']==['local','fixed','duplicate']+list(map(str,range(16)))).all()
import csv
with open(sys.argv[1]) as f:
    codes = np.array([r['D'] for r in csv.DictReader(f)]).reshape(64,2,19)
assert (codes[:,0,3:]==codes[:,1,3:]).all()
assert (codes[:,0,1]==codes[:,1,1]).all()
r = a['full']
g = r[:,:,3:].mean(2)-r[:,:,0]
print(r[:,:,:3].mean(0),g.mean(0))
for d in (g[:,1]-g[:,0],r[:,1,1]-r[:,1,0]):
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['setup_s'][:,0,0].sum(),a['fit_s'][:,:,0].sum(),a['audit_s'].sum())
