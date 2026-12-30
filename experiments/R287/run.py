import csv
import sys
from itertools import product
from fractions import Fraction as F
from time import perf_counter
from math import exp,expm1,log1p,prod
import numpy as np


def verify():
    for L in (3,4,8):
        h = 2**L
        for n in range(1,7):
            mass = diff = 0
            for x in product(range(4),repeat=n+1):
                b = prod(4*h-3 if i==j else 1 for i,j in zip(x,x[1:]))
                a = (4*h)**n if len(set(x))==1 else 0
                mass += b
                diff += abs(a-b)
            assert mass==4*(4*h)**n
            assert F(diff,2*mass)==1-F(4*h-3,4*h)**n


def trial():
    verify()
    for L in (4,8,12,16,24,32,48,64):
        h = 2**L
        n = L*L
        start = perf_counter()
        gap = -.75*expm1(h*log1p(-1/h))
        tv = -expm1(n*log1p(-.75/h))
        flag = -expm1(n*log1p(-1/h))
        analytic = perf_counter()-start
        assert 0<tv<=flag<=n/h
        seq = fast = None
        if L<=16:
            T = np.eye(4)*(1-1/h)+.25/h
            start = perf_counter()
            v = np.array([1.,0.,0.,0.])
            for _ in range(h):
                v = v@T
            seq = perf_counter()-start
            start = perf_counter()
            powered = np.linalg.matrix_power(T,h)
            fast = perf_counter()-start
            np.testing.assert_allclose([v[0],powered[0,0]],1-gap,atol=1e-10,rtol=0)
        yield [L,h,n,gap,tv,flag,gap/2,gap*(1-tv)/2,gap*(1-flag)/2,analytic,seq,fast]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L horizon transitions gap tv flag_tv no_data risk flag_risk formula_s sequential_s power_s'.split())
        out.writerows(trial())
