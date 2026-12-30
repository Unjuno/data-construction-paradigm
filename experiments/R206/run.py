import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R205.run import np,ordered,A,B,source,search,population,posterior

SIZES = (16384,131072)
ARMS = ('initial','greedy','random','population','bits')


def prepare(seed,tables,D):
    rng = np.random.default_rng([206,seed])
    oracle = search(seed,D)[0][1]
    counts = np.zeros((2,27,27))
    for prev,n in zip((0,*SIZES),SIZES):
        start = perf_counter()
        for c,p in enumerate(tables):
            counts[c] += rng.multinomial(n-prev,p.ravel()).reshape(27,27)
        assert (counts.sum((1,2))==n).all()
        delta = (counts[0]-counts[1])/n
        empirical = (delta+delta.T)/2
        gen = perf_counter()-start
        maps,count,gs,rs = search(seed,empirical)
        yield n,empirical,[*maps[:3],oracle,maps[3]],count,gen,gs,rs


def trial():
    start = perf_counter()
    p = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    tables = [q.T@q/54 for q in np.split(p,2)]
    D = source()
    np.testing.assert_allclose(tables[0]-tables[1],D,atol=1e-14)
    runs = [(s,list(prepare(s,tables,D))) for s in range(20600,20632)]
    setup = perf_counter()-start
    for rho in (.45,.75):
        laws = population(rho)
        for seed,run in runs:
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,laws[state])
            for n,E,maps,count,gen,gs,rs in run:
                for arm,M in zip(ARMS,maps):
                    start = perf_counter()
                    post = posterior(counts@M,np.log(laws@M).T)
                    cost = perf_counter()-start
                    code = 'm'+''.join(map(str,M.argmax(1)))
                    yield [rho,seed,n,arm,code,abs(M.T@E@M).sum()/2,abs(M.T@D@M).sum()/2,
                           post.max(1).mean(),(post.argmax(1)==state//54).mean(),count,gen,gs,rs,setup,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed n arm code empirical true_tv accuracy realized candidates gen_s greedy_s random_s setup_s eval_s'.split())
        out.writerows(trial())
