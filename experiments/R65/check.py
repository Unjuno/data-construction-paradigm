from run import np,filtering,source,policies,histories

_,_,ratio = source(1,policies()['fixed8'])
_,h,k = histories(2,1/128)
r = ratio[h,k+8]
assert (r>0).all()
np.testing.assert_array_equal(filtering(r,.5),np.full(r.shape,.5))
for j in (0,17,511):
    x = r.copy()
    x[:,j:] *= .01
    np.testing.assert_array_equal(filtering(x)[:,:j+1],filtering(r)[:,:j+1])
np.testing.assert_allclose(filtering(r)+filtering(1/r),1,atol=1e-12)
