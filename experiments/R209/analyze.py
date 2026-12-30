from run import np,sys,ARMS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,32,5)
assert (a['seed']==np.arange(20900,20932)[:,None]).all()
assert (a['arm']==ARMS).all()
assert (a['code'][0]==a['code'][1]).all()
for k in ('empirical','true_tv','accuracy','realized'):
    print(k,a[k].mean(1))
for i in (0,2,4):
    d = (a['accuracy'][:,:,1]-a['accuracy'][:,:,i]).mean(0)
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['candidates'][0].sum(0),a['gen_s'][0,:,0].sum(),a['greedy_s'][0].sum(0),a['unused_random_s'][0].sum(),a['eval_s'].sum())
