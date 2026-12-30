import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R204.run import np,MAPS,posterior,population,A,B,ordered

ARMS = ('initial','greedy','random','bits','raw')


def source():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m)
                     for pair in A+B for m in range(2) for k in range(-4,5)])
    a,b = np.split(laws,2)
    return (a.T@a-b.T@b)/len(a)


def draw(rng,n):
    x = rng.integers(4,size=(n,27))
    while True:
        missing = ~np.eye(4,dtype=bool)[x].any(1).all(1)
        if not missing.any():
            return x
        x[missing] = rng.integers(4,size=(missing.sum(),27))


def score(x,D):
    M = np.eye(4)[x]
    return abs((M.transpose(0,2,1)@D)@M).sum((1,2))/2


def search(seed,D):
    start = perf_counter()
    rng = np.random.default_rng([205,seed])
    initial = draw(rng,1)
    x = initial[0].copy()
    best = score(initial,D)[0]
    count = 1
    for _ in range(20):
        ix,j = np.where(x[:,None]!=np.arange(4))
        candidates = np.tile(x,(len(j),1))
        candidates[np.arange(len(j)),ix] = j
        candidates = candidates[np.eye(4,dtype=bool)[candidates].any(1).all(1)]
        values = score(candidates,D)
        count += len(values)
        if values.max()<=best+1e-14:
            break
        best = values.max()
        x = candidates[rng.choice(np.flatnonzero(values>=best-1e-14))]
    greedy_s = perf_counter()-start
    start = perf_counter()
    pool = np.vstack([initial,draw(rng,count-1)])
    rand = pool[score(pool,D).argmax()]
    random_s = perf_counter()-start
    return [np.eye(4)[z] for z in (initial[0],x,rand)]+[MAPS['bits'],MAPS['raw']],count,greedy_s,random_s


def trial():
    start = perf_counter()
    D = source()
    runs = [(s,*search(s,D)) for s in range(20500,20532)]
    total = perf_counter()-start
    for rho in (.45,.75):
        laws = population(rho)
        for seed,maps,count,gs,rs in runs:
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,laws[state])
            for arm,M in zip(ARMS,maps):
                tv = abs(M.T@D@M).sum()/2
                start = perf_counter()
                post = posterior(counts@M,np.log(laws@M).T)
                cost = perf_counter()-start
                code = 'm'+'.'.join(map(str,M.argmax(1)))
                yield [rho,seed,arm,code,tv,post.max(1).mean(),(post.argmax(1)==state//54).mean(),
                       count,gs,rs,total,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm code tv accuracy realized candidates greedy_s random_s total_s eval_s'.split())
        out.writerows(trial())
