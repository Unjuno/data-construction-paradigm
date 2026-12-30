from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(14700,14732)[:,None]).all()
assert (a['law']==[0,1]).all()
for k in a.dtype.names[2:9]:
    d = a[k][:,0]-a[k][:,1]
    print(k,a[k].mean(0),d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
old = np.genfromtxt('../R152/permutation.csv',delimiter=',',names=True)
assert abs(a['informed'].mean()-old['informed'].mean())<.0004
assert abs(a['center'][:,1].mean()-1/3)<.005
print(a['setup_s'].max(),*[a[k].sum() for k in a.dtype.names[-3:]])
