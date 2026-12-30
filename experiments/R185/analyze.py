from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(18500,18532)[:,None]).all()
assert (a['reads']==[3,4,6]).all()
for k in ('marginal','upper','lower','covariance','reference','acc'):
    print(k,a[k].mean(0))
for k,s in [('marginal',1),('upper',-1),('acc',1)]:
    d = s*(a[k][:,0]-a[k][:,1])
    print(d.mean(),*t.interval(.9833,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['elapsed_s'][:,-1].sum())
