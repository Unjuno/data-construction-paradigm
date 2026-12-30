from run import proxy, np, calibrate
from R21.run import channel
from R19.run import oracle

truth = [a/b for a,b in (oracle(1024,k) for k in range(1,9))]
np.testing.assert_allclose(proxy(np.arange(1025))@channel(16,1),truth,atol=1e-12,rtol=0)
assert calibrate(np.array([1,1]),np.array([0.,.4]))[0]==.2
