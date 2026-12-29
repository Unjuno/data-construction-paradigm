from scipy.special import roots_jacobi
from run import np,signs,binom,E
for i,e in enumerate(E):
    x,w = roots_jacobi(10,3*(1-e)-1,3*e-1)
    p = (x+1)/2
    w /= w.sum()
    np.testing.assert_allclose([p@w,(p*p)@w],[e,.75*e**2+.25*e],atol=1e-11,rtol=0)
    for h in range(9):
        u = np.arange(h+1)
        a = binom.pmf(u[:,None],h,p)@w
        np.testing.assert_allclose((a+a[::-1])/2,signs(h)[:,i],atol=1e-11,rtol=0)
        prior = .75*binom.pmf(u,h,e)
        prior[0] += .25*(1-e)
        prior[-1] += .25*e
        distance = abs(signs(h)[:,i]-(prior+prior[::-1])/2).sum()
        if h<=3:
            assert distance<1e-11
        if h==4:
            assert distance>1e-6
