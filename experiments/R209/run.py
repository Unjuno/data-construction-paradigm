import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R207.run import np,estimate,ordered,A,B,source,search,population,posterior
from R147.run import PERM
from R204.run import MAPS

ARMS = ('naive','reverse','wrong','initial','bits')


def project(E,p):
    assert (p[p]==np.arange(27)).all()
    return (E-E[np.ix_(p,p)])/2


def prepare(seed,laws):
    start = perf_counter()
    E = estimate(seed,64,laws)
    gen = perf_counter()-start
    arms = []
    for obj in (E,project(E,PERM[-1]),project(E,PERM[2])):
        maps,n,gs,rs = search(seed,obj)
        if arms:
            np.testing.assert_array_equal(init,maps[0])
        init = maps[0]
        arms.append((maps[1],obj,n,gs,rs))
    return gen,arms+[(m,E,0,0,0) for m in (init,MAPS['bits'])]


def trial():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    D = source()
    np.testing.assert_allclose(D,project(D,PERM[-1]),atol=1e-14)
    assert not np.allclose(D,project(D,PERM[2]))
    runs = [(s,*prepare(s,laws)) for s in range(20900,20932)]
    for rho in (.45,.75):
        p = population(rho)
        for seed,gen,arms in runs:
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            for arm,(M,obj,n,gs,rs) in zip(ARMS,arms):
                start = perf_counter()
                post = posterior(counts@M,np.log(p@M).T)
                elapsed = perf_counter()-start
                code = 'm'+''.join(map(str,M.argmax(1)))
                yield [rho,seed,arm,code,abs(M.T@obj@M).sum()/2,abs(M.T@D@M).sum()/2,
                       post.max(1).mean(),(post.argmax(1)==state//54).mean(),n,gen,gs,rs,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm code empirical true_tv accuracy realized candidates gen_s greedy_s unused_random_s eval_s'.split())
        out.writerows(trial())
