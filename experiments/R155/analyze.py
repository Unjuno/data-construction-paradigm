from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(15400,15432)[:,None]).all()
assert (a['law']==[0,1]).all()
for k in ('weighted','equal','hard','invariant'):
    print(k,a[k].mean(0))
    if k!='weighted':
        d = (a[k]-a['weighted']).mean(1)
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['eval_s'].sum())
