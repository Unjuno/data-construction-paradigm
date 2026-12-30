from run import np, simulate, decay

x = np.random.default_rng(33).normal(size=(64,24))
for law,fn in [(simulate,np.tanh),(decay,lambda d:d/(1+d*d))]:
    q,v,h = np.split(x.copy(),3,1)
    for n in range(1,25):
        force = np.zeros_like(q)
        for shift in [-1,1]:
            d = np.roll(q,shift,1)-q
            force += d+.3*fn(d)
        u = v+.2*force
        v = .94*u
        q += .2*v
        old = h.sum(1)
        h = .8*h+.1*(np.roll(h,1,1)+np.roll(h,-1,1))+.5*(u*u-v*v)
        actual,speed,_ = law(x,steps=n)
        np.testing.assert_allclose(actual,h,atol=1e-12)
        np.testing.assert_allclose(speed,v,atol=1e-12)
        np.testing.assert_allclose(actual.sum(1)-old,.5*(u*u-v*v).sum(1),atol=1e-12)
