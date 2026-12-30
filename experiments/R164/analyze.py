from run import np,sys,DESIGNS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(3,32,7)
assert (a['rho']==np.array([.3,.6,.9])[:,None,None]).all()
assert (a['seed']==np.arange(16400,16432)[:,None]).all()
assert (np.stack([a['views'],a['spacing']],-1)==DESIGNS).all()
assert (a['selected']==np.eye(7)[a['validation'].argmin(2)]).all()
m = a['mse']
s = (a['selected']*m).sum(2)
j = a['validation'].mean(0).argmin(1)
common = m[:,np.arange(32),j]
print(np.bincount(j,minlength=7),common.mean(1),s.mean(1),common.mean(),s.mean())
for other in (common,m[:,:,4],m.mean(2),m[:,:,6]):
    d = (other-s).mean(0)
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['search_s'][:,:,0].sum(),a['audit_s'][:,:,0].sum(),a['ref_s'][:,0,0].sum())
