import csv
import sys
from pathlib import Path
from time import perf_counter
from decimal import Decimal,localcontext
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R292.run import sample,invert,lograte,np


def endpoint(L,a,b):
    h = float(2**L)
    return 1+.75*np.expm1(h*np.log1p(-np.exp2(lograte(L,a,32*b/L))/h))


def check(L):
    with localcontext() as ctx:
        ctx.prec = 130
        for a,b in ((1,-1),(0,0),(-1,1)):
            z = Decimal(3*a)/16-Decimal(2*b*(L-4))/L
            h = 2**L
            exact = Decimal('.25')+Decimal('.75')*(1-Decimal(2)**z/h)**h
            assert abs(float(exact)-endpoint(L,a,b))<1e-14


def trial():
    for L in (16,32,64,128,256):
        check(L)
        for seed in range(30200,30264):
            a,b = np.random.default_rng([293,seed]).uniform(-1,1,(2,1024))
            truth = endpoint(L,a,b)
            for arm,n in enumerate((65536,64*L**2)):
                rng = np.random.default_rng([293,seed,L,n])
                start = perf_counter()
                u,v = [sample(rng,k,n//2,a,32*b/L) for k in (4,7)]
                gen = perf_counter()-start
                start = perf_counter()
                aa,dd = invert(7,u,v)
                bb = dd*L/32
                pred = endpoint(L,aa.clip(-1,1),bb.clip(-1,1))
                cost = perf_counter()-start
                yield [L,seed,arm,n,abs(pred-truth).mean(),(abs(bb)>1).mean(),gen,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L seed arm n mae clipped gen_s infer_s'.split())
        out.writerows(trial())
