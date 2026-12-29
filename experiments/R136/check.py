from run import *
for L in (4,8):
    x,base,(p,k,o,mode) = sample(136,L,180000)
    y = hits(np.random.default_rng([136,137,L]),L,p,o,mode)
    idx = (k+4)*4+2*(o<0)+mode
    n = np.bincount(idx)
    expected = references(L).ravel()
    assert (abs(np.bincount(idx,weights=y)/n-expected)<5*np.sqrt(expected*(1-expected)/n)+.0001).all()
    assert not matrix(x[:20],base[:20],np.zeros(27,bool))[:,9:].any()
    full = matrix(x[:20],base[:20],np.ones(27,bool))
    np.testing.assert_array_equal(full,np.tile(base[:20],3))
