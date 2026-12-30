import csv
import sys
from itertools import combinations,islice
from math import comb
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R301.run import np,risk

POSITIONS = np.arange(-12,12)
START = np.arange(-15,12)
WINDOW = ((POSITIONS[:,None]-START>=0)&(POSITIONS[:,None]-START<4)).astype(np.int8)
MISS = np.array([(1+15*k)*16**(4-k) for k in range(5)],np.int64)


def score(batch,L,shifts):
    N = 2**(L+1)
    count = WINDOW[batch].sum(1,dtype=np.int8)
    miss = MISS[count]
    total = miss.sum(1)+(N-len(START))*16**4
    good = sum(miss[:,(START+d>=0)&(START+d<8)].sum(1) for d in shifts)
    return (N-10)*good+2*len(shifts)*total


def convert(v,L,shifts):
    N = 2**(L+1)
    gap = .75*(np.exp(N/2*np.log1p(-1/N))-np.exp(N/2*np.log1p(-4/N)))
    return gap/2*v/(10*(N-8)*16**4*len(shifts))


def sweep(L,shifts):
    sets = combinations(range(24),8)
    best = None
    winners = []
    n = 0
    while chunk:=list(islice(sets,8192)):
        batch = np.array(chunk)
        v = score(batch,L,shifts)
        z = POSITIONS[batch[0]]
        expected = np.mean([risk(z,L,d) for d in shifts])
        np.testing.assert_allclose(convert(v[0],L,shifts),expected,atol=1e-13,rtol=0)
        if best is None or v.min()<best:
            best,winners = v.min(),[]
        winners.extend(batch[v==best])
        n += len(batch)
    assert n==comb(24,8)
    return best,np.array(winners)


def trial():
    start = perf_counter()
    base = (0,8)
    target = (2,4,6)
    value,winners = sweep(8,base)
    search = perf_counter()-start
    start = perf_counter()
    test = score(winners,12,target)
    oracle,other = sweep(12,target)
    audit = perf_counter()-start
    for idx,(z,v) in enumerate(zip(winners,test)):
        yield [idx,','.join(map(str,POSITIONS[z])),value,convert(value,8,base),v,
               convert(v,12,target),convert(oracle,12,target),len(other),search,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('idx offsets source_num source target_num target oracle oracle_count search_s audit_s'.split())
        out.writerows(trial())
