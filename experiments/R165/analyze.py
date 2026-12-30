from run import np,sys,DESIGNS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,7)
assert (a['seed']==np.arange(16500,16532)[:,None,None]).all()
assert (a['rho']==np.array([.45,.75])[:,None]).all()
assert (np.stack([a['views'],a['spacing']],-1)==DESIGNS).all()
assert (a['common']==np.eye(7)[(a['low']+a['high']).argmin(2)]).all()
for j,k in enumerate(('low','high')):
    assert (a['nearest'][:,j]==np.eye(7)[a[k][:,j].argmin(1)]).all()
assert (a['opposite']==a['nearest'][:,::-1]).all()
m = a['mse']
s,c,o = [(m*a[k]).sum(2) for k in ('nearest','common','opposite')]
print(m.mean(0),s.mean(0),c.mean(0),o.mean(0))
for other in (c,o,m[:,:,4],m[:,:,6]):
    d = (other-s).mean(1)
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['search_s'][:,0,0].sum(),a['audit_s'][:,:,0].sum(),a['ref_s'].max())
