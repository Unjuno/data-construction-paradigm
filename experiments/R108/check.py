from run import np,Path,train,choose,exponent
from scipy.stats import binom
x,y = train(10700)
a,_,b,*_ = choose(x,y,'grid',10700)
old = np.genfromtxt(Path(__file__).parents[1]/'R107/powers.csv',delimiter=',',names=True)
row, = old[(old['seed']==10700)&(old['chosen']==1)]
assert (a,b)==(row['a'],row['b'])
rows = []
for L in (4,6,8,10,12):
    n = 16*L**2
    k = np.arange(-4,5)
    p = .5+k/(8*L)
    j = np.arange(n+1)
    v = ((2*j/n-1)**2)@binom.pmf(j[:,None],n,p).mean(1)
    expected = np.mean((k/(4*L))**2)
    assert abs(v-(expected+(1-expected)/n))<1e-12
    rows.extend([[1/L,1,1/L],[-1/L,-1,1/L]])
assert abs(exponent(np.array(rows))-1)<1e-12
