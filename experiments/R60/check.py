from itertools import product
from run import np,ERRORS

assert abs(ERRORS.mean()-.275)<1e-12
for h in range(1,5):
    rates = np.array(list(product(ERRORS,repeat=h)))
    for signs in product((0,1),repeat=h):
        for truth in (0,1):
            bad = np.array(signs)!=truth
            exact = np.where(bad,rates,1-rates).prod(1).mean()
            approx = .275**bad.sum()*.725**(h-bad.sum())
            assert abs(exact-approx)<1e-12
