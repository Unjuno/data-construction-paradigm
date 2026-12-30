from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(17100,17132)[:,None]).all()
assert (a['iid']==[0,1]).all()
assert (a['n']==64).all()
for k in ('fraction','adaptive','peer','pooled','midpoint','half'):
    print(k,a[k].mean(0))
for k in ('peer','pooled','half'):
    d = (a[k]-a['adaptive']).mean(1)
    print(k,d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
