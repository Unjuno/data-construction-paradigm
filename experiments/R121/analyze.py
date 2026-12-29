import sys
from scipy.stats import t
from run import np,VIEWS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,7)
assert (a['views']==VIEWS).all() and (a['seed']==np.arange(12100,12164)[:,None]).all()
assert (a['views']*a['worlds']==512).all()
print(a['risk'].mean(0),a['equality'].sum(0),(a['best']==a['second']).sum(0))
d = a['risk'][:,0]-a['risk'][:,2]
print(d.mean(),t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8) if np.ptp(d)>0 else 'constant')
print(a['generation_s'].sum(),a['search_s'].sum(0),a['audit_s'].max())
