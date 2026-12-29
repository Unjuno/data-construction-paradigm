from run import *
x = data(140,4,n=128,v=8)[0]
t = next(learn(140))[2]
for val in (0,1):
    ix = np.flatnonzero(t==val)
    z = np.eye(27)[x][:,:,ix]
    f = z.sum((0,1))
    u = z-z.sum(2,keepdims=True)*f/f.sum()
    u -= u.mean(0)
    ref = sum(u[:,i].T@u[:,j] for i in range(8) for j in range(8) if i!=j)/(127*56)
    q = transform(f)
    np.testing.assert_allclose(q.T@covariance(x)[np.ix_(ix,ix)]@q,ref,atol=1e-14,rtol=0)
