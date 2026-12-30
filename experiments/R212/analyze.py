from run import np,sys,ARMS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,32,5)
assert (a['seed']==np.arange(21200,21232)[:,None]).all()
assert (a['arm']==ARMS).all()
assert (a['code'][0]==a['code'][1]).all()
for k in ('fid','fc','pid','pc'):
    print(k,np.bincount(a[k][0,:,0],minlength=6))
for i,k in enumerate(('fid','pid')):
    mask = a[k][0,:,0]==5
    assert (a['code'][0,mask,i]==a['code'][0,mask,3]).all()
print(a['accuracy'].mean(1),a['realized'].mean(1))
for j in (1,2,3,4):
    d = (a['accuracy'][:,:,0]-a['accuracy'][:,:,j]).mean(0)
    print(d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std()>0 else 'constant')
print(*[a[k][0,:,0].sum() for k in ('gen_s','pair_s','fourier_s')])
print(a['candidates'][0].sum(0),a['greedy_s'][0].sum(0),a['unused_s'][0].sum(),a['eval_s'].sum())
