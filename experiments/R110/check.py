from run import *
from R109.run import train as original
x,y,c = train(110)
u,v = original(110)
np.testing.assert_array_equal(x,u)
np.testing.assert_array_equal(y,v)
assert abs(c-np.mean((np.arange(-4,5)/4)**2))<.03
a,b = (design(x,k,c) for k in ['hand','frozen'])
np.testing.assert_allclose(predict(fit(a,y),a),predict(fit(b,y),b),atol=1e-12)
