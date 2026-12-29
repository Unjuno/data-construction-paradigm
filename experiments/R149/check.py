from run import np,product
rng = np.random.default_rng(149)
a,b,y = rng.random((3,20))
w = rng.random(15)
direct = np.mean((b+w[:,None]*(a-b)-y)**2)
assert abs(direct-product(w,a,b,y))<1e-14
from run import deployment
assert deployment(149)[0][0].shape==(8192,16)
