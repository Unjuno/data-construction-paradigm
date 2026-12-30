import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R225.run import np,select,draw,laws,evaluate,score,counts
from R147.run import PERM

ARMS = ('free','exchange','invariant')
R = PERM[-1]
SWAP = np.array([0,2,1,3])


def menu(seed,arm):
    rng = np.random.default_rng([seed,arm])
    action = SWAP if arm==1 else np.arange(4)
    fixed = np.where(action==np.arange(4))[0]
    a = np.where(R==np.arange(27))[0]
    b = np.where(R>np.arange(27))[0]
    x = np.empty((132,27),int)
    ids = np.arange(len(x))
    attempts = 0
    while len(ids):
        attempts += len(ids)
        if arm==0:
            x[ids] = rng.integers(4,size=(len(ids),27))
        else:
            x[np.ix_(ids,a)] = rng.choice(fixed,size=(len(ids),len(a)))
            v = rng.integers(4,size=(len(ids),len(b)))
            x[np.ix_(ids,b)] = v
            x[np.ix_(ids,R[b])] = action[v]
        ids = ids[~np.eye(4,dtype=bool)[x[ids]].any(1).all(1)]
    if arm:
        np.testing.assert_array_equal(x[:,R],action[x])
    else:
        np.testing.assert_array_equal(x,draw(np.random.default_rng([seed,arm]),132))
    return x,attempts


def trial():
    p = laws(12,.6)
    locked = []
    for seed in range(23300,23364):
        for i in range(3):
            j = (seed+i)%3
            start = perf_counter()
            codes,attempts = menu(seed,j)
            gen = perf_counter()-start
            first,idx,budget,cost = select(p,codes,0)
            assert budget==5280
            M = np.eye(4)[codes[idx]]
            tv = score(p@M,*counts(8))
            if j==2:
                assert tv<1e-10
            locked.append([seed,j,first,idx,attempts,tv,gen,cost,
                           'm'+''.join(map(str,codes[idx])),M])
    start = perf_counter()
    maps = [row[-1] for row in locked]
    y = [evaluate(maps,32,r,32) for r in (.35,.85)]
    cost = perf_counter()-start
    for row,low,high in zip(locked,*y):
        if row[1]==2:
            assert max(low,high)<1e-10
        yield [*row[:-1],(1+low)/2,(1+high)/2,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm first idx attempts tv gen_s search_s code low high audit_s'.split())
        out.writerows(trial())
