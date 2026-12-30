from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(17200,17232)[:,None]).all()
assert (a['order']==[0,1,2]).all()
assert (a['n']==64).all()
assert np.max(np.ptp(a['midpoint'],axis=1))<1e-12
for k in ('purity','fraction','adaptive','peer','pooled','midpoint','half'):
    print(k,a[k].mean(0))
for d in (a['adaptive']-a['pooled']).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
