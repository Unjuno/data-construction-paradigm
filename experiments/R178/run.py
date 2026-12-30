import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R177.run import np,ORDERS,targets,prepare,orders,evaluate

SIZES = (8,16,32,64,128)


def corrected(row,params,n):
    z,v = row[:,:2].T
    g = z.reshape(-1,n)
    h = (v-params[2]*z).reshape(-1,n)
    between = np.cov(g.mean(1),h.mean(1))[0,1]
    noise = ((g-g.mean(1,keepdims=True))*(h-h.mean(1,keepdims=True))).mean()/(n-1)
    return between,noise


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(17800,17832):
        start = perf_counter()
        data,params = prepare(seed,tables)
        setup = perf_counter()-start
        start = perf_counter()
        for rate,row in orders(seed,data):
            for n in SIZES:
                result = evaluate(row,params,n)
                between,noise = corrected(row,params,n)
                np.testing.assert_allclose(abs(between),result[0],atol=1e-12)
                reject = abs(between-noise)>.0005
                risk = result[5] if reject else result[4]
                yield [seed,rate,n,*result,between,noise,int(reject),risk,setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed flip n score reject screened old adaptive pooled midpoint between noise fallback corrected setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
