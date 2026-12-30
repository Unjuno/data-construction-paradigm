from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(16500,16532)[:,None]).all()
assert (a['mixed']==[0,1]).all()
assert (a['n']==64).all()
np.testing.assert_allclose(a['midpoint'][:,0],a['midpoint'][:,1])
for k in ('peer','pooled','midpoint','permutation','mean','sd'):
    print(k,a[k].mean(0))
for k in ('pooled','permutation'):
    for d in (a[k]-a['peer']).T:
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
