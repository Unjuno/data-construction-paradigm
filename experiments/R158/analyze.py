from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,2)
assert (a['seed']==np.arange(15700,15732)[:,None,None]).all()
assert (a['rho']==np.array([.3,.6,.9])[:,None]).all()
assert (a['law']==[0,1]).all()
for k in ('weighted','mixture','equal','center','mixcenter'):
    print(k,a[k].mean(0))
for d in (a['weighted']-a['mixture']).reshape(32,6).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['eval_s'].sum())
