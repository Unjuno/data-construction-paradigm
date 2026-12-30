from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(15400,15432)[:,None]).all()
assert (a['law']==[0,1]).all()
for k in ('center','own','cross','raw'):
    print(k,a[k].mean(0))
for diff in (a['own']-a['cross'],a['cross']-a['raw']):
    for d in diff.T:
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
assert abs(a['center'][:,1].mean()-1/3)<.005
print(a['setup_s'].max(),a['eval_s'].sum())
