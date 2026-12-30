from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,2)
assert (a['seed']==np.arange(16500,16532)[:,None,None]).all()
assert (a['rho']==np.array([.45,.75])[:,None]).all()
assert (a['law']==[0,1]).all()
assert (a['n'].sum(2)==4096).all()
for k in ('weight','own','midpoint','informed','shift'):
    print(k,a[k].mean(0),(a[k]*a['n']).sum()/a['n'].sum())
for k in ('midpoint','shift'):
    d = ((a[k]-a['own'])*a['n']).sum((1,2))/8192
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0,0].sum(),a['audit_s'][:,:,0].sum(),a['ref_s'].max())
