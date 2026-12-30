from run import np,sys,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,4)
assert (a['seed']==np.arange(16500,16532)[:,None,None]).all()
assert (a['rho']==np.array([.45,.75])[:,None]).all()
assert (a['n']==SIZES).all()
for k in ('correct','mae','informed','estimated','fixed','midpoint'):
    print(k,a[k].mean((0,1)))
for d in (a['estimated']-a['informed']).mean(1).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['search_s'][:,0,0].sum(),a['cal_s'][:,0,0].sum(),a['audit_s'][:,:,0].sum(),a['cumulative_s'][:,:,-1].sum(),a['ref_s'].max())
