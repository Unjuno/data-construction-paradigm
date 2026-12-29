from scipy.stats import binomtest
from run import sys,np,population,equality
from R119.analyze import analyze
analyze(sys.argv[1],12000)
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
x = a[(a['arm']=='paired')&(a['chosen']==1)]
n = int(x['equality'].sum())
print(n,binomtest(n,len(x)).proportion_ci(method='exact'))
for L in (4,8,16,32):
    s = population(L)
    print(L,equality()+1,s.argmax()+1,(abs(s-s.max())<1e-12).sum(),s.max(),s.max()-np.sort(s)[-2])
