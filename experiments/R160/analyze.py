from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,5)
assert (a['seed']==np.arange(16000,16032)[:,None]).all()
assert (a['views']==[0,1,4,16,64]).all()
for k in ('variance','mse','accuracy'):
    print(k,a[k].mean(0))
for d in (a['variance'][:,3],(a['mse']-a['variance'])[:,3],a['variance'][:,3]-a['variance'][:,4]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['eval_s'].sum())
