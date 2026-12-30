from run import np,sys,ARMS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,32,5)
assert (a['seed']==np.arange(20500,20532)[:,None]).all()
assert (a['arm']==ARMS).all()
assert (a['code'][0]==a['code'][1]).all()
assert (a['tv'][:,:,1:3]>=a['tv'][:,:,:1]-1e-12).all()
for k in ('tv','accuracy','realized'):
    print(k,a[k].mean(1))
for i in (0,2,3):
    for d in a['accuracy'][:,:,1]-a['accuracy'][:,:,i]:
        print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['candidates'][0,:,0].sum(),a['greedy_s'][0,:,0].sum(),a['random_s'][0,:,0].sum(),a['total_s'].max(),a['eval_s'].sum())
