from run import *
for p in (.35,.5,.625):
    x,y = likelihood(p)
    a,b = classes(p)
    for v,law in (([x,y],a),(b,b)):
        z,w = [np.outer(u,u) for u in v]
        assert abs(residual(histogram(2,law.shape[1]),law)-2*(z*w/(z+w)).sum())<1e-12
    off = ~np.eye(3,dtype=bool)
    np.testing.assert_allclose(y[off]/x[off],.4,atol=1e-14)
