from run import *
from R149.run import deployment
(x,z),b,latent = deploy(14700,149)
old,base,y = deployment(14700)
np.testing.assert_array_equal(old,[x,z])
np.testing.assert_array_equal(b,base)
assert not np.array_equal(x,deploy(14700)[0][0])
