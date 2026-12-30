from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(15700,15732)[:,None]).all()
assert (a['law']==[0,1]).all()
for k in ('weighted','mixture','equal','gap'):
    print(k,a[k].mean(0))
for d in ((a['mixture']-a['weighted'])*[1,-1]).T:
    print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['eval_s'].sum())
