from run import *
from R133.run import population
from R143.run import bank,sample
for o in (-1,1):
    law = laws(32,o)
    np.testing.assert_allclose(law[0],population(32),atol=1e-13,rtol=0)
    seq,w,_ = path_laws(.5,.6,4)
    steps = np.array([[z for k in r for z in sorted([1]*k+[0]*(2-k),reverse=o==1)] for r in seq])
    for i in (0,1):
        codes = steps[:,i:i+6].reshape(-1,3,2).sum(2)@np.array([9,3,1])
        np.testing.assert_allclose(w@np.eye(27)[codes],law[i,8:10],atol=1e-13)
    for mode in (0,1):
        x = simulate(np.random.default_rng(144),np.full(20000,.5),np.full(20000,o),np.full(20000,mode))
        for i in (0,1):
            assert abs(np.bincount(x[i].ravel(),minlength=27)/x[i].size-law[i,8+mode]).max()<.005
m = next(lock(144))[4]
b,f,h,y = bank(144,8,m)
u,v = features(sample(144,8)[0],m)
np.testing.assert_array_equal(f,u)
np.testing.assert_array_equal(h,v)
