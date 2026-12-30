from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,7)
assert (a['seed']==np.arange(16100,16132)[:,None]).all()
assert (a['views']==[16,8,8,4,4,2,2]).all()
for k in ('variance','mse','accuracy'):
    print(k,a[k].mean(0))
assert (a["spacing"]==[1,1,2,1,5,1,11]).all()
for d in (a["variance"][:,i]-a["variance"][:,4] for i in [0,3]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['eval_s'].sum())
