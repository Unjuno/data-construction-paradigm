from run import np,sys,SIZES
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,64,3)
assert (a['seed']==np.arange(21000,21064)[:,None]).all()
assert (a['arm']==np.arange(3)).all()
assert (a['code'][0]==a['code'][1]).all()
for n in SIZES:
    ids = a['n'+str(n)][0,:,0]
    print(n,np.bincount(ids,minlength=6),binomtest(int((ids==5).sum()),64).proportion_ci())
print(a['accuracy'].mean(1),a['realized'].mean(1))
print(a['candidates'][0].sum(0),a['gen_s'][0,:,0].sum(),a['greedy_s'][0].sum(0),a['unused_s'][0].sum(),a['eval_s'].sum())
