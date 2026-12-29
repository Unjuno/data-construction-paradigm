from itertools import product
from run import np,likelihood,ERRORS

p = .5+np.arange(-4,5)/256
q = 2*p*(1-p)
for n in (2,4,6):
    h,k,w = likelihood(n)
    for j,rates in enumerate((ERRORS,np.array([ERRORS.mean()]))):
        up = np.r_[rates,1-rates]
        probs = np.stack(np.broadcast_arrays(q[:,None]*(1-up),1-q[:,None],q[:,None]*up))
        a = np.zeros(len(w))
        for path in product((-1,0,1),repeat=n):
            index = (k==sum(path))&(h==sum(map(abs,path)))
            a[index] += probs[np.array(path)+1].prod(0).mean()
        np.testing.assert_allclose(w[:,j],a,atol=1e-13,rtol=0)
