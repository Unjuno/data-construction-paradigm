from run import fit,np
assert fit(np.array([0,1,1,0]),np.array([[0,-1],[0,0],[1,0],[-1,-1]]))==(2,1,.5)

from run import GRIDS

# Independent three-point interpolation of conditional squared loss.
e = GRIDS[-1].mean()
x = np.array([0.,.5,1.])
coef = np.polyfit(x,(1-e)*x**2+e*(1-x)**2,2)
q = np.arange(515)/514
np.testing.assert_allclose(np.polyval(coef,q),e*(1-e)+(q-e)**2,atol=1e-14,rtol=0)
