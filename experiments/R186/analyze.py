from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(18600,18632)[:,None]).all()
assert (a['spacing']==SPACINGS).all()
for k in ('left','right','learned','ignore','equal','previous'):
    print(k,a[k].mean(0),a[k].mean())
for k in ('equal','ignore','previous'):
    d = (a['learned']-a[k])[:,1]
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['elapsed_s'][:,-1].sum())
