import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R149.run import np,expit,learn,classify,PERM,simulate,references,infer


def deploy(seed,namespace=150):
    rng = np.random.default_rng([namespace,seed,2])
    k = rng.integers(-4,5,8192)
    o = rng.choice([-1,1],8192)
    mode = rng.integers(2,size=8192)
    x = simulate(rng,.5+k/256,mode,16)
    z = PERM[rng.integers(6,size=x.shape),x]
    base = np.column_stack([np.ones(len(k)),np.full(len(k),1/32),o/32])
    return (x,z),base,(k,o,mode)


def lock():
    return [(s,list(learn(s))[:2],classify(s)[0]) for s in range(14700,14732)]


def trial():
    start = perf_counter()
    models = lock()
    setup = perf_counter()-start
    for seed,pair,score in models:
        start = perf_counter()
        views,base,(k,o,mode) = deploy(seed)
        generation = perf_counter()-start
        for s,x in enumerate(views):
            clock = perf_counter()
            a,b = [infer(x,base,r[2],r[3]) for r in pair]
            split = perf_counter()
            w = expit(score[x].sum(1))
            end = perf_counter()
            if not s:
                ref = b
            else:
                np.testing.assert_allclose(ref,b,rtol=0,atol=1e-12)
            weights = [w,np.random.default_rng([150,seed,s]).permutation(w),.5,1.-s,1.,0.]
            pred = np.array([b+u*(a-b) for u in weights])
            y = references(32)[k+4,(o<0).astype(int),mode]
            errors = ((pred-y)**2).mean(1)
            diff = (b-y)**2-(a-y)**2
            yield [seed,s,w.mean(),np.mean((w>.5)==(s==0)),np.corrcoef(w,diff)[0,1],
                   *errors,setup,generation,split-clock,end-split]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed scrambled weight accuracy corr reused shuffle equal known ordinary invariant setup_s gen_s pred_s route_s'.split())
        out.writerows(trial())
