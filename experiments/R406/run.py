import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R404.run import np,scan,laws,policy,indicators,TRUE,BLOCK,DEN,maps,validate,action,mean
from R400.run import laws as original

_,HITS,_,_ = scan(6)
HALF = maps(indicators(),HITS)[1][8]
DATA = {d:list(laws(d)) for d in (7,8)}


def risks(code,batches,v):
    counts = batches.sum(0)
    raw = counts@HITS
    half = counts@HALF
    oracle = int((TRUE@v).max(1).sum())
    result = [F(0),F(0)]
    for m in code:
        ix = [i for i in range(7) if m>>i&1]
        r = raw[ix].sum(0)
        for i,s in enumerate((r,half[ix].sum(0))):
            result[i] += mean(BLOCK[m]@v,action(s,r))
    return [(oracle-y)/(16*DEN) for y in result]


def trial(seed):
    code = policy(np.random.default_rng(seed))
    for d in DATA:
        for j,p,v in DATA[d]:
            rng = np.random.default_rng([406,seed,d,j])
            batches = rng.multinomial(128,p.ravel(),size=4).reshape(4,*p.shape)
            start = perf_counter()
            gain = validate(code,batches,HITS,HALF)
            cost = perf_counter()-start
            raw,half = risks(code,batches,v)
            yield [seed,d,j,gain,raw,half,raw-half if gain>0 else 0,raw-half if gain>8 else 0,cost]


def batch(seed):
    return list(trial(seed))


if __name__=='__main__':
    for (j,p,v),(jj,pp,vv) in zip(DATA[8],original(),strict=True):
        assert j==jj and np.allclose(p,pp,atol=1e-15,rtol=0) and np.array_equal(v,vv)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed distance j score raw half original margin seconds'.split())
        for rows in pool.map(batch,range(406000,406256)):
            out.writerows(rows)
