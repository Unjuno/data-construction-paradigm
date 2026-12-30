from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(17000,17032)[:,None]).all()
assert (a['iid']==[0,1]).all()
assert (a['n']==64).all()
np.testing.assert_allclose(a['cov'][:,0],-.15**2/63)
for k in ('cov','group','peer','pooled','midpoint','permutation'):
    print(k,a[k].mean(0))
g = a['permutation']-a['peer']
for d in (g[:,0],g[:,1],g[:,1]-g[:,0]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
