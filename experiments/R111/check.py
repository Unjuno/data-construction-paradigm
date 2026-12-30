from run import np,train,observe,moments,design
from R110.run import train as old
from R109.run import sample
x,y,params = train(111)
a,b,c = old(111)
np.testing.assert_array_equal(x,a)
np.testing.assert_array_equal(y,b)
assert abs(params[0]-c)<1e-12
x,p,o,k,h = observe(np.random.default_rng(113),32,50000)
np.testing.assert_array_equal(x,sample(np.random.default_rng(113),32,50000)[0])
s,n,_ = moments(h)
v = ((2*p-1)**2).mean()
assert abs(s-v)<.00012 and abs(n-(1-v)/256)<.00012
