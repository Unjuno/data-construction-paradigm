from run import *
np.testing.assert_array_equal(P@P,P)
np.testing.assert_array_equal(P.T,P)
for L in (4,8,16):
    v = population(L).reshape(9,2,27)
    np.testing.assert_allclose(v,v[::-1,:,::-1],atol=1e-14)
    x = data(134,L,n=128,v=4)[0]
    z = np.eye(27)[x]
    z -= z.mean(0)
    ref = sum(z[:,i].T@z[:,j] for i in range(4) for j in range(4) if i!=j)/(127*12)
    np.testing.assert_allclose(ref,covariance(x),atol=1e-14,rtol=0)
