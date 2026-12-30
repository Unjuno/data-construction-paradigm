import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R225.run import np,laws,select,draw
from R213.run import features

TEST = (.35,.85)


def fit(seed,old,p):
    menu = seed-100
    codes = draw(np.random.default_rng(menu),264)
    rng = np.random.default_rng([226,seed,0])
    start = perf_counter()
    labels = np.repeat([0,1],4096)
    state = labels*54+rng.integers(54,size=len(labels))
    counts = rng.multinomial(32,p[state])
    y = np.column_stack([labels,rng.permutation(labels)])*2-1
    w = rng.normal(size=(4,256))/.10
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-start
    models = []
    for arm in range(3):
        first,idx,budget,cost = select(p,codes,arm)
        row = old[(old['seed']==menu)&(old['arm']==arm)][0]
        assert (first,idx,budget)==(row['first'],row['idx'],5280)
        M = np.eye(4)[codes[idx]]
        start = perf_counter()
        x = features(counts,M,w,b)
        beta = np.linalg.solve(x.T@x+.001*len(x)*np.eye(256),x.T@y)
        models.append((M,idx,beta,cost,perf_counter()-start))
    return w,b,gen,models


def trial():
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R225/shortlist.csv',delimiter=',',names=True)
    p = laws(12,.6)
    locked = [(s,*fit(s,old,p)) for s in range(22600,22664)]
    for j,rho in enumerate(TEST):
        p = laws(32,rho)
        for seed,w,b,gen,models in locked:
            start = perf_counter()
            rng = np.random.default_rng([226,seed,j+1])
            state = rng.integers(108,size=2048)
            counts = rng.multinomial(32,p[state])
            test = perf_counter()-start
            for arm,(M,idx,beta,cost,training) in enumerate(models):
                start = perf_counter()
                pred = features(counts,M,w,b)@beta>0
                elapsed = perf_counter()-start
                yield [seed,rho,arm,idx,*(pred==state[:,None]//54).mean(0),
                       cost,gen,training,test,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho arm idx accuracy shuffled search_s gen_s fit_s test_s infer_s'.split())
        out.writerows(trial())
