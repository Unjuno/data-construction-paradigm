from itertools import product
from run import mixture,np,HAZARDS

lr = np.array([[.7,2.,1.5,.25,.1,6.]])
out,weights,bf = mixture(lr)
for i in range(6):
    arr = []
    for h in HAZARDS:
        a = np.zeros(2)
        for path in product((0,1),repeat=i+1):
            w = .5
            for j in range(i):
                w *= (lr[0,j] if path[j] else 1)*(h if path[j]!=path[j+1] else 1-h)
            a[path[-1]] += w
        arr.append(a)
    a = np.array(arr)
    assert abs(out[0,0,i]-a[:,1].sum()/a.sum())<1e-12
    changed = lr.copy()
    changed[:,i:] *= 4
    np.testing.assert_allclose(mixture(changed)[0][:,:,:i+1],out[:,:,:i+1])
np.testing.assert_allclose(weights,np.exp(bf)/np.exp(bf).sum(0))
