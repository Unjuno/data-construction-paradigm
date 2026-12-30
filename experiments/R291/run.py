import sys
import csv
from itertools import product
from time import perf_counter
import numpy as np

SIGNS = np.array(list(product((-1,1),repeat=2)))
DESIGNS = ((7,),(4,),(4,7),(6,),(8,))


def refresh(k,signs=SIGNS):
    a,d = signs.T
    return np.exp2(-k+(3*a-d*(k-4))/16)


def values(signs=SIGNS):
    return 1+.75*np.expm1(2**32*np.log1p(-refresh(32,signs)))


def predict(ll,y):
    order = np.argsort(y)
    w = np.exp(ll[:,order]-ll.max(1,keepdims=True))
    index = (2*w.cumsum(1)>=w.sum(1,keepdims=True)).argmax(1)
    return y[order[index]]


def trial():
    assert refresh(7)[0]==refresh(7)[3]
    assert len(set(zip(refresh(4),refresh(7))))==4
    y = values()
    for seed in range(30000,30064):
        for j,design in enumerate(DESIGNS):
            rng = np.random.default_rng([seed,j])
            n = 65536//len(design)
            ll = np.zeros((1024,4))
            start = perf_counter()
            draws = []
            for k in design:
                p = .75*refresh(k)
                x = rng.binomial(n,np.repeat(p,256))
                draws.append((x[:,None],p))
            gen = perf_counter()-start
            start = perf_counter()
            for x,p in draws:
                ll += x*np.log(p)+(n-x)*np.log1p(-p)
            result = predict(ll,y)
            cost = perf_counter()-start
            errors = abs(result.reshape(4,256)-y[:,None]).mean(1)
            yield [seed,j,*errors,errors.mean(),gen,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed design mm mp pm pp mae gen_s infer_s'.split())
        out.writerows(trial())
