from run import np,sys,DESIGNS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,7)
assert (a['seed']==np.arange(16200,16232)[:,None]).all()
assert (np.stack([a['views'],a['spacing']],-1)==DESIGNS).all()
assert (a['selected']==np.eye(7)[a['validation'].argmin(1)]).all()
m = a['mse']
s = (a['selected']*m).sum(1)
print(a['selected'].sum(0),a['validation'].mean(0),m.mean(0),s.mean())
for d in (m[:,0]-s,m.mean(1)-s,m[:,4]-s):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['search_s'][:,0].sum(),a['audit_s'][:,0].sum(),a['ref_s'].max())
