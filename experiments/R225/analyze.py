from run import np,sys
from scipy.stats import t
a = np.sort(np.genfromtxt(sys.argv[1],delimiter=',',names=True),order=['seed','arm']).reshape(64,4)
assert (a['seed']==np.arange(22500,22564)[:,None]).all()
assert (a['arm']==np.arange(4)).all()
assert (a['states']==[5280,5280,5280,2640]).all()
assert (a['idx']<[132,32,264,16]).all()
y = (a['low']+a['high'])/2
for j in (1,2,3):
    d = y[:,0]-y[:,j]
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(y.mean(0),a['cost'].sum(0),a['audit_s'].max(),(a['idx'][:,0]!=a['first'][:,0]).sum())
