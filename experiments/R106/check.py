from run import np,features,sample,design
x = sample(np.random.default_rng(106),8,128)[0]
y = x.copy()
y[:,1] *= -1
np.testing.assert_array_equal(features(x,'blind'),features(y,'blind'))
np.testing.assert_array_equal(features(x,'full'),design(x,'scaled'))
a = features(x,'decay')
np.testing.assert_array_equal(a[:,3::4],-features(y,'decay')[:,3::4])
assert not a[:,2::4].any() and a[:,3::4].any()
