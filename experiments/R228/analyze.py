from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3)
assert (a['seed']==np.arange(22500,22564)[:,None]).all()
assert (a['rho']==[.35,.6,.85]).all()
for k in ('single','mixture','vote','oracle'):
    assert (a[k]<=a['oracle']+1e-12).all()
    print(k,a[k].mean(0))
for d in (a['mixture']-a['single']).T:
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['setup_s'][:,0].sum(),a['audit_s'].sum())
