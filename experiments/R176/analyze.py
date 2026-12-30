from run import np,sys
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(17600,17632)[:,None]).all()
assert (a['law_order']==[0,1]).all()
x,y = a['score'].T
wins = np.sign(y[:,None]-x[None,:])*.5+.5
counts = np.random.default_rng(176).multinomial(32,np.ones(32)/32,20000)/32
print(a['cov'].mean(0),a['score'].mean(0))
print(wins.mean(),np.quantile(((counts@wins)*counts).sum(1),[.025,.975]))
print((y>x).sum(),binomtest(int((y>x).sum()),32).proportion_ci())
print(a['fit_s'][:,0].sum(),a['cumulative_s'][:,1].sum())
