from pathlib import Path
from time import perf_counter
from itertools import permutations
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R147.run import np,PERM,sample,learn,histogram,joint,inputs,losses,predict,references,population

SLOTS = np.array(list(permutations(range(3))))
REP = np.array([0,1,2])
SIZES = (1,8,64,256)


def scores(seed):
    x = sample(seed,12)[0]
    p = (1+np.bincount(x.ravel(),minlength=27))/(x.size+27)
    p = (p+p[PERM[-1]])/2
    return np.log(p[PERM[REP]]).T


def choose(seed,v,lik,prob):
    rng = np.random.default_rng([152,seed,v])
    total = np.zeros((2048,27),int)
    for prev,n in zip((0,*SIZES),SIZES):
        total += rng.multinomial(n-prev,prob,size=len(total))
        values = total@lik
        j = (values>=values.max(1,keepdims=True)-1e-11).argmax(1)
        yield n,np.bincount(REP[j],minlength=6)/len(j)


def compose(v,j):
    return np.flatnonzero((SLOTS==SLOTS[v,SLOTS[j]]).all(1)).item()


def risks(model,laws,table,features):
    _,_,mask,head,*_ = model
    counts,mult = histogram(16,4)
    preds = [predict(head,x) for x in features]
    results = []
    for perm in PERM:
        m,_ = joint(laws,*mask[:,perm],counts,mult)
        results.append(np.mean([losses(m,table[:,i,:].reshape(-1),pred)[1][0]
                                for i,pred in enumerate(preds)]))
    return np.array(results)


def trial():
    start = perf_counter()
    models = [(s,list(learn(s))[:2],scores(s)) for s in range(14700,14732)]
    setup = perf_counter()-start
    laws = population(32)
    features = [inputs(histogram(16,4)[0],o) for o in (1,-1)]
    table = references(32)
    for seed,pair,lik in models:
        start = perf_counter()
        choices = [list(choose(seed,v,lik,laws.mean(0)[np.argsort(perm)])) for v,perm in enumerate(PERM)]
        diagnostic = perf_counter()-start
        clock = perf_counter()
        ordinary,inv = [risks(model,laws,table,features) for model in pair]
        np.testing.assert_allclose(inv,inv[0],atol=1e-12,rtol=0)
        np.testing.assert_allclose(ordinary,ordinary[::-1],atol=1e-12,rtol=0)
        audit = perf_counter()-clock
        for v,choices_v in enumerate(choices):
            ids = np.array([compose(v,j) for j in range(6)])
            for n,freq in choices_v:
                yield [seed,v,n,freq[SLOTS[ids,1]==1].sum(),freq[ids==0].sum(),
                       freq@ordinary[ids],ordinary[v],ordinary[0],inv[0],setup,diagnostic,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed permutation n center exact restored raw informed invariant setup_s diagnostic_s audit_s'.split())
        out.writerows(trial())
