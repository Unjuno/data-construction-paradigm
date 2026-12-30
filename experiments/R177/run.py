import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R175.run import np,batch,train,targets,peers,reliability
from R176.run import moments

ORDERS = (-1,0,.1,.25,.4,.5)


def prepare(seed,tables):
    (a,lo),(b,hi) = [train(seed,p) for p in (.3,.9)]
    left,right = [moments(batch(seed,12,0,4096,p)[0]).mean(0) for p in (.3,.9)]
    np.testing.assert_allclose([lo,hi],[left[0],right[0]])
    slope = (right[1]-left[1])/(hi-lo)
    rows = []
    for split,p in [(172,.45),(173,.75)]:
        x,y,m = batch(seed,32,split,4096,p,tables[p])
        low,high = [np.clip(x@v,0,1) for v in (a,b)]
        rows.append(np.column_stack([moments(x),low-y,high-low,m]))
    return np.vstack(rows),(lo,hi,slope)


def orders(seed,data):
    shuffled = np.random.default_rng([172,seed]).permutation(data)
    flips = np.random.default_rng([175,seed]).random(len(data))
    yield -1,data
    for rate in ORDERS[1:]:
        tags = np.logical_xor(shuffled[:,4],flips<rate)
        assert abs(np.mean(tags!=shuffled[:,4])-rate)<.04
        yield rate,shuffled[np.argsort(tags,kind='stable')]


def evaluate(data,params,n):
    lo,hi,slope = params
    z,v,e,d,_ = data.T
    g = z.reshape(-1,n)
    w = np.clip((peers(z,n)-lo)/(hi-lo),0,1)
    r = reliability(z,n)
    avg = g.mean(1)
    resid = v.reshape(-1,n).mean(1)-slope*avg
    score = abs(np.cov(avg,resid)[0,1])
    tail = np.mean(avg<lo-2*g.std(1,ddof=1)/np.sqrt(n))
    adaptive,pooled,midpoint = [np.mean((e+u*d)**2) for u in
                                (w.mean()+r*(w-w.mean()),w.mean(),.5)]
    return [score,int(score>.0005),pooled if score>.0005 else adaptive,
            pooled if tail>.1 else adaptive,adaptive,pooled,midpoint]


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(17700,17732):
        start = perf_counter()
        data,params = prepare(seed,tables)
        setup = perf_counter()-start
        start = perf_counter()
        for rate,row in orders(seed,data):
            for n in (64,):
                yield [seed,rate,n,*evaluate(row,params,n),setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed flip n score reject screened old adaptive pooled midpoint setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
