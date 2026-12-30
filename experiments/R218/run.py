import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R216.run import np,TRAIN,TEST,laws,features,curricula,pairs,PERM,search
from R209.run import project


def contrasts(tables):
    matrices = []
    for rho in TRAIN:
        a,b = np.split(tables[rho],2)
        matrices.append((a.T@a-b.T@b)/54)
    exact = [matrices[1],np.average(matrices,axis=0,weights=[1365,1366,1365])]
    for D in exact:
        np.testing.assert_allclose(D,project(D,PERM[-1]),atol=1e-14)
    return exact


def fit(seed,tables,exact):
    start = perf_counter()
    labels = np.repeat([0,1],4096)
    src = curricula(np.random.default_rng([218,seed,0]),tables,np.repeat([0,1,0],4096))
    rng = np.random.default_rng([218,seed,1])
    counts = curricula(rng,tables,labels)[1]
    w = rng.normal(size=(4,256))/.1
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-start
    models = []
    for samples,D in zip(src,exact):
        x,y,_ = np.split(samples,3)
        E = project(pairs(x,64)-pairs(y,64),PERM[-1])
        for obj in (E,D):
            maps,n,gs,rs = search(seed,obj)
            M = maps[1]
            start = perf_counter()
            f = features(counts,M,w,b)
            beta = np.linalg.solve(f.T@f+.001*len(f)*np.eye(256),f.T@(2*labels-1))
            fit_s = perf_counter()-start
            info = [abs(D).sum()/2,np.linalg.norm(obj-D),abs(M.T@D@M).sum()/2,n,gs,rs,fit_s]
            models.append((M,beta,info))
    return gen,w,b,models


def trial():
    start = perf_counter()
    tables = {r:laws(12,r) for r in TRAIN}
    exact = contrasts(tables)
    setup = perf_counter()-start
    locked = [(s,*fit(s,tables,exact)) for s in range(21800,21832)]
    for j,rho in enumerate(TEST):
        p = laws(32,rho)
        for seed,gen,w,b,models in locked:
            start = perf_counter()
            rng = np.random.default_rng([218,seed,j+2])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            test = perf_counter()-start
            for i,(M,beta,info) in enumerate(models):
                start = perf_counter()
                pred = features(counts,M,w,b)@beta>0
                elapsed = perf_counter()-start
                yield [rho,seed,i//2,i%2,*info,'m'+''.join(map(str,M.argmax(1))),
                       (pred==state//54).mean(),setup,gen,test,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed diverse exact tv error code_tv candidates greedy_s unused_s fit_s code accuracy setup_s gen_s test_s infer_s'.split())
        out.writerows(trial())
