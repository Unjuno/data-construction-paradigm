import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.run import observe
from run import np, simulate, diff, fit

x = np.random.default_rng(0).normal(size=(30,24))
h,v,p = simulate(x,steps=1)
np.testing.assert_allclose((h-p).sum(1),.5*(.94**-2-1)*(v*v).sum(1))
np.testing.assert_allclose(p.sum(1),x[:,16:].sum(1))
np.testing.assert_allclose(diff(h).sum(1),0,atol=1e-12)
np.testing.assert_allclose(simulate(x,0)[0],observe(x)['heat'])
r = x.copy()
r[:,:16] *= -1
np.testing.assert_allclose(simulate(x)[0],simulate(r)[0])
np.testing.assert_allclose(simulate(x)[1],-simulate(r)[1])
w = np.eye(24)
a = np.ones((24,8))
b,c = fit(x,h,w,a,[slice(None)],frozen=True)
assert np.array_equal(w,b) and not np.array_equal(a,c)
