import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R222.run import np,laws,draw,counts,score,evaluate


def select(p,codes,arm):
    start = perf_counter()
    def rank(ids,n):
        c,m = counts(n)
        tv = np.array([score(p@M,c,m) for M in np.eye(4)[codes[ids]]])
        return ids[np.argsort(-tv,kind='stable')],len(c)*len(ids)
    if arm==0:
        first,cost = rank(np.arange(132),3)
        final,extra = rank(np.sort(first[:16]),8)
        cost += extra
    else:
        width,n = [(32,8),(264,3),(16,8)][arm-1]
        final,cost = rank(np.arange(width),n)
        first = final
    return first[0],final[0],cost,perf_counter()-start


def trial():
    p = laws(12,.6)
    locked = []
    for seed in range(22500,22564):
        codes = draw(np.random.default_rng(seed),264)
        for i in range(4):
            arm = (seed+i)%4
            first,idx,cost,timing = select(p,codes,arm)
            locked.append([seed,arm,first,idx,cost,timing,np.eye(4)[codes[idx]]])
    start = perf_counter()
    maps = [r[-1] for r in locked]
    y = [(1+evaluate(maps,32,r,32))/2 for r in (.35,.85)]
    audit = perf_counter()-start
    for row,low,high in zip(locked,*y):
        yield [*row[:-1],low,high,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm first idx states cost low high audit_s'.split())
        out.writerows(trial())
