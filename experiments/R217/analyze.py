from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32)
assert (a['seed']==np.arange(21600,21632)).all()
assert (a['rho']==np.array(TEST)[:,None]).all()
for k in ('single','replay','corrected'):
    print(k,a[k].mean(1))
for k in ('replay','single'):
    d = (a['corrected']-a[k])[::2].mean(0)
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
ix = a['fid'][0]==0
print(ix.sum(),a['candidates'][0,ix].sum(),a['greedy_s'][0,ix].sum(),a['unused_s'][0].sum(),a['setup_s'][0].sum(),a['eval_s'].sum())
