import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R209.run import np,ordered,A,B,PERM,project,search,population,posterior
from R207.run import pairs

SIZES = (64,256,1024,4096)


def distances(a,b):
    return np.array([np.linalg.norm(a-b[np.ix_(p,p)]) for p in PERM])


def prepare(seed,laws):
    start = perf_counter()
    rng = np.random.default_rng([210,seed])
    draws = [rng.multinomial(64,p[rng.integers(54,size=4096)]).astype(float) for p in np.split(laws,2)]
    ids = []
    for n in SIZES:
        a,b = [pairs(x[:n],64) for x in draws]
        dist = distances(a,b)
        ids.append(dist.argmin())
    gen = perf_counter()-start
    E = a-b
    p = PERM[ids[-1]]
    obj = (E-E[np.ix_(p,p)])/2
    runs = []
    for D in (obj,E,project(E,PERM[-1])):
        if np.allclose(D,0,atol=1e-15):
            from R205.run import draw
            M = np.eye(4)[draw(np.random.default_rng([205,seed]),1)[0]]
            runs.append((M,1,0,0))
        else:
            maps,n,gs,rs = search(seed,D)
            runs.append((maps[1],n,gs,rs))
    return ids,dist,gen,runs


def trial():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    exact = distances(*[p.T@p/54 for p in np.split(laws,2)])
    print('population distances',exact)
    assert exact[-1]<1e-12 and exact[:-1].min()>1e-10
    locked = [(s,*prepare(s,laws)) for s in range(21000,21064)]
    for rho in (.45,.75):
        p = population(rho)
        for seed,ids,dist,gen,runs in locked:
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            for arm,(M,n,gs,rs) in enumerate(runs):
                start = perf_counter()
                post = posterior(counts@M,np.log(p@M).T)
                cost = perf_counter()-start
                yield [rho,seed,arm,*ids,*dist,'m'+''.join(map(str,M.argmax(1))),
                       post.max(1).mean(),(post.argmax(1)==state//54).mean(),n,gen,gs,rs,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm n64 n256 n1024 n4096 d0 d1 d2 d3 d4 d5 code accuracy realized candidates gen_s greedy_s unused_s eval_s'.split())
        out.writerows(trial())
