import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R214.run import np,laws,features
from R212.run import prepare

TRAIN = (.30,.60,.90)
TEST = (.45,.60,.75)


def fit(seed,tables):
    clock = perf_counter()
    info,arms = prepare(seed,tables[.6])
    discovery = perf_counter()-clock
    clock = perf_counter()
    rng = np.random.default_rng([215,seed,0])
    labels = np.repeat([0,1],4096)
    state = labels*54+rng.integers(54,size=len(labels))
    assignment = np.tile(np.repeat(TRAIN,[1365,1366,1365]),2)
    single = rng.multinomial(64,tables[.6][state])
    diverse = single.copy()
    for rho in (.3,.9):
        ix = assignment==rho
        diverse[ix] = rng.multinomial(64,tables[rho][state[ix]])
    assert (diverse.sum(1)==64).all()
    w = rng.normal(size=(4,256))/.1
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-clock
    models = []
    for j in (0,4):
        M = arms[j][0]
        for counts in (single,diverse):
            clock = perf_counter()
            x = features(counts,M,w,b)
            beta = np.linalg.solve(x.T@x+.001*len(x)*np.eye(256),x.T@(2*labels-1))
            models.append((M,beta,perf_counter()-clock))
    return info[0],discovery,gen,w,b,models


def trial():
    tables = {r:laws(12,r) for r in TRAIN}
    locked = [(s,*fit(s,tables)) for s in range(21500,21532)]
    for j,rho in enumerate(TEST):
        p = laws(32,rho)
        for seed,fid,disc,gen,w,b,models in locked:
            clock = perf_counter()
            rng = np.random.default_rng([215,seed,j+1])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            test = perf_counter()-clock
            for i,(M,beta,cost) in enumerate(models):
                clock = perf_counter()
                pred = features(counts,M,w,b)@beta>0
                elapsed = perf_counter()-clock
                yield [rho,seed,i//2,i%2,fid,'m'+''.join(map(str,M.argmax(1))),
                       (pred==state//54).mean(),disc,gen,cost,test,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed human diverse fid code accuracy discovery_s gen_s fit_s test_s infer_s'.split())
        out.writerows(trial())
