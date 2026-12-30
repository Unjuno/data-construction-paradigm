from run import np,sys,ARMS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,3)
assert (a['seed']==np.arange(21300,21332)[:,None]).all()
assert (a['rho']==np.array([.6,.45,.75])[:,None,None]).all()
assert (a['arm']==ARMS).all()
assert (a['code']==a['code'][0]).all()
for k in ('accuracy','shuffled','posterior','informed'):
    print(k,a[k].mean(1))
for d in a['accuracy'][1:,:,0]:
    print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print((a['fid'][0,:,0]==5).sum())
print(a['discovery_s'][0,:,0].sum(),a['gen_s'][0,:,0].sum(),a['fit_s'][0].sum(),a['test_s'][:,:,0].sum(),a['infer_s'].sum(),a['audit_s'].sum())
