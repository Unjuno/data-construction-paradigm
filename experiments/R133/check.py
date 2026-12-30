from run import *
x = data(133,n=200,v=5)[0]
z = np.eye(27)[x]
z -= z.mean(0)
ref = sum(z[:,i].T@z[:,j] for i in range(5) for j in range(5) if i!=j)/(199*20)
np.testing.assert_allclose(ref,covariance(x),atol=1e-14,rtol=0)
for mode in (0,1):
    rng = np.random.default_rng(133+mode)
    a = simulate(rng,np.full(10000,.45),np.full(10000,mode),20)
    prob = path_laws(.45,.6,3)[1][mode]
    assert abs(np.bincount(a.ravel())/a.size-prob).max()<.005
