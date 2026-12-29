from run import observe, mi, np, counter

rng = np.random.default_rng(99)
x = rng.binomial(1024,4/128,50000)
noise = rng.exponential(size=(len(x),15))
np.testing.assert_array_equal(observe(x,noise,1,0),np.minimum(x,15))
for pair in [(.75,.2),(.125,.8),(.375,0)]:
    y = observe(x,noise,*pair)
    np.testing.assert_allclose(np.bincount(y,minlength=16)/len(x),
                               counter(16,*pair)[:,3],atol=.01)
assert mi(np.arange(16),np.arange(16))==4
