from run import np, simulate, diff, rollout, fit

x = np.random.default_rng(12).normal(size=(100,24))
w = fit(x[:,:16],simulate(x,alpha=0,steps=1)[1],'linear')
np.testing.assert_allclose(w,.94*np.array([1,.2,.2]),atol=1e-5)
for n in (1,6,24):
    h,_,p = simulate(x,alpha=0,steps=n)
    np.testing.assert_allclose(rollout(x,n,'passive'),diff(p),atol=1e-12)
    np.testing.assert_allclose(rollout(x,n,'spring',.94*np.array([1,.2,.2])),diff(h),atol=1e-12)
