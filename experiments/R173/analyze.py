from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(17300,17332)[:,None]).all()
assert (a['order']==[0,1,2]).all()
assert (a['n']==64).all()
assert np.max(np.ptp(a['midpoint'],axis=1))<1e-12
for k in ('signal','bound','reject','guarded','adaptive','peer','pooled','midpoint','half'):
    print(k,a[k].mean(0))
d = a['adaptive']-a['guarded']
for d in (d[:,2],-d[:,0]):
    if d.std(ddof=1)==0:
        print("constant contrast, t interval undefined",d.mean())
        continue
    print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
