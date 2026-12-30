from run import *
from R135.run import train
m = masks(137)
np.testing.assert_array_equal(m[0],next(train(137))[2])
b,f,y = bank(137,8,m)
a = matrix(b,f,'joint')
z = design(b,f[:,1],f[:,0])
np.testing.assert_allclose(predict(fit(a,y),a),predict(fit(z,y),z),atol=1e-11,rtol=0)
np.testing.assert_array_equal(np.sort(f[:,1]),np.sort(f[:,3]))
