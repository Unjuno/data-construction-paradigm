import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R212.run import np,ordered,A,B,prepare,population,posterior

ARMS = ('auto','naive','bits')


def source():
    return np.stack([ordered(.5+k/96,.6,[pair],m)
                     for pair in A+B for m in range(2) for k in range(-4,5)])


def features(counts,M,w,b):
    x = (counts@M)/counts.sum(1,keepdims=True)
    np.testing.assert_allclose(x.sum(1),1)
    return np.sqrt(2/len(b))*np.cos(x@w+b)


def train(seed,laws):
    start = perf_counter()
    info,arms = prepare(seed,laws)
    discovery = perf_counter()-start
    start = perf_counter()
    rng = np.random.default_rng([213,seed,0])
    labels = np.repeat([0,1],4096)
    ids = labels*54+rng.integers(54,size=len(labels))
    counts = rng.multinomial(64,laws[ids])
    y = np.column_stack([labels,rng.permutation(labels)])*2-1
    w = rng.normal(size=(4,256))/.10
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-start
    models = []
    for j in (0,2,4):
        start = perf_counter()
        M = arms[j][0]
        x = features(counts,M,w,b)
        beta = np.linalg.solve(x.T@x+len(x)*.001*np.eye(256),x.T@y)
        models.append((M,beta,perf_counter()-start))
    return info[0],discovery,gen,w,b,models


def trial():
    laws = source()
    locked = [(s,*train(s,laws)) for s in range(21300,21332)]
    for j,(rho,n,p) in enumerate(((.6,64,laws),(.45,256,population(.45)),(.75,256,population(.75)))):
        for seed,fid,disc,gen,w,b,models in locked:
            start = perf_counter()
            rng = np.random.default_rng([213,seed,j+1])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(n,p[state])
            label = state//54
            test_gen = perf_counter()-start
            for arm,(M,beta,fit) in zip(ARMS,models):
                start = perf_counter()
                pred = features(counts,M,w,b)@beta>0
                infer = perf_counter()-start
                start = perf_counter()
                post = posterior(counts@M,np.log(p@M).T)
                audit = perf_counter()-start
                yield [seed,rho,n,arm,fid,'m'+''.join(map(str,M.argmax(1))),
                       *(pred==label[:,None]).mean(0),post.max(1).mean(),
                       (post.argmax(1)==label).mean(),disc,gen,fit,test_gen,infer,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho n arm fid code accuracy shuffled posterior informed discovery_s gen_s fit_s test_s infer_s audit_s'.split())
        out.writerows(trial())
