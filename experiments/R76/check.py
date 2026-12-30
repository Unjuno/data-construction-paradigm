from run import np,lookup,validate,MIXED,GRIDS,world

p,t = world(8)
mu,q = lookup(64)
for d in (0,8,32):
    for j in (0,22,45,64):
        w = p**j*(1-p)**(2*(64-d)-j)
        np.testing.assert_allclose(mu[d][j],t@w/w.sum())
for h in range(33):
    np.testing.assert_allclose(q[h,:h+1]+q[h,:h+1][::-1],1)
loss,lead = validate(np.random.default_rng(1),64,N=100)
for a,b,k in MIXED:
    expected = [loss[a,i] if lead[a,i]>=k else loss[b,i] for i in range(100)]
    np.testing.assert_array_equal(expected,np.where(lead[a]>=k,loss[a],loss[b]))
    assert np.all((loss>=0)&(loss<=1))
