from run import np,realized,world,validate
rng = np.random.default_rng(777)
p,t = world(8)
for i in (0,1):
    for j,prob in enumerate(p):
        obs = realized(rng,np.full(50000,prob),np.full(50000,i))
        truth = t[i,j]
        assert abs(obs.mean()-truth)<5*np.sqrt(truth*(1-truth)/len(obs))
a,b = validate(np.random.default_rng(0),128)
x,y,_,_,z = validate(np.random.default_rng(0),128,return_predictions=True)
np.testing.assert_array_equal(a,(x-z)**2)
np.testing.assert_array_equal(b,y)
